"""The supervised training WORKER — the child process of the subprocess run supervisor.

First emits a ``hello`` that binds its static backend manifest and environment identity, then reads a
``run_dispatch`` :class:`WorkerMessage` (the immutable RunPlan, by value) from stdin. After accepting
the dispatch it streams JSON-lines on **stdout**: ``run_accepted`` (with the pid and the sealed
configuration hash of the one execution variant the plan carries, null for echo) → ``event`` per
RunEvent → ``terminal_result`` (the RunManifest + a FailureTaxonomy outcome). stdout is exclusively
the protocol channel (one JSON WorkerMessage per line, flushed); **stderr is free** for telemetry.

Running in its own process is the whole point: it lets the PARENT time out and KILL a hung run — the
thing the in-process watchdog can only *detect* — and isolates a backend crash (a segfault, a CUDA
abort) from the core. Dependency-light at import (the heavy stack is lazy-imported by the runner it
dispatches to, never here).
"""

from __future__ import annotations

import itertools
import os
import sys
from typing import Any, TextIO

from corpus_studio.platform.backends import backend_manifest_digest, get_worker_backend
from corpus_studio.platform.common import HashRef, JsonObject, Ref
from corpus_studio.platform.contracts import (
    FailureRecord,
    HelloBody,
    RunDispatchBody,
    WorkerBody,
    WorkerMessageType,
)
from corpus_studio.platform.enums import FailureTaxonomy
from corpus_studio.platform.worker_protocol import (
    PROTOCOL_VERSION as PROTOCOL_VERSION,
    WorkerProtocolError,
    build_worker_message,
    decode_worker_message,
    encode_worker_message,
    parse_worker_body,
)

_message_ids = itertools.count()


def _send(
    msg_type: WorkerMessageType,
    body: WorkerBody | JsonObject,
    *,
    correlation_id: str | None = None,
    out: Any = None,
) -> None:
    """Write one worker→core :class:`WorkerMessage` as a single flushed JSON line on stdout. Only the
    run's own (single) thread writes here — an event per completed step — so PROGRESS, not a liveness
    ping, is what reaches the parent (a bare liveness heartbeat would keep ticking on an independent
    thread even while the TRAINING thread is hung, defeating the parent's kill-on-stall)."""
    stream = out if out is not None else sys.stdout
    envelope = build_worker_message(
        msg_type,
        body,
        message_id=f"w-{next(_message_ids)}",
        correlation_id=correlation_id,
        direction="worker_to_core",
    )
    stream.write(encode_worker_message(envelope) + "\n")
    stream.flush()


def _build_runner(runner_name: str, corpus_root: str = ".") -> Any:
    """The Runner for ``runner_name`` in the subprocess worker - delegates to the shared
    ``runners.build_lane_runner`` factory so the worker and the in-process ``platform_run`` path route
    lanes identically (the two used to drift). ``corpus_root`` anchors a pretraining plan's relative
    shard locations."""
    from corpus_studio.platform.runners import build_lane_runner  # noqa: PLC0415

    return build_lane_runner(runner_name, corpus_root=corpus_root)


def _apply_allocator_policy(plan: Any) -> str:
    """Apply the plan's SEALED ``allocator_policy`` to ``PYTORCH_CUDA_ALLOC_CONF`` BEFORE any torch
    import - AUTHORITATIVELY. torch reads that variable once at first CUDA init, so the sealed policy
    must OWN it: any launcher-inherited conf is DISCARDED, not merged. Merging would let an ambient
    ``expandable_segments`` survive a sealed paged run (the measured seq-4096 CUDA managed-memory
    illegal-access the planner fails closed on), and would make the returned evidence lie. ``default``
    CLEARS the variable (the process default); every other policy sets EXACTLY its fragment. Returns the
    TRUE effective conf (evidence that the DECLARED policy was EXECUTED; declared != executable). A
    parameterized policy (``max_split_size`` / ``garbage_collection``) whose sealed numeric parameter is
    missing, or any policy this worker does not implement, FAILS CLOSED with a
    :class:`WorkerProtocolError`. The policy comes only from the hash-verified plan, never the launcher."""
    from corpus_studio.platform.enums import AllocatorPolicy  # noqa: PLC0415

    policy = getattr(plan, "allocator_policy", AllocatorPolicy.default)
    if policy == AllocatorPolicy.default:
        # Sealed default == the process default allocator: clear any launcher-inherited conf so torch
        # does not silently run under an unsealed allocator while the evidence records "default".
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        return "default"
    if policy == AllocatorPolicy.expandable_segments:
        fragment = "expandable_segments:True"
    elif policy == AllocatorPolicy.max_split_size:
        megabytes = getattr(plan, "allocator_max_split_size_mb", None)
        if megabytes is None:
            raise WorkerProtocolError(
                "sealed allocator_policy 'max_split_size' has no allocator_max_split_size_mb - "
                "refusing to silently run under the default allocator"
            )
        fragment = f"max_split_size_mb:{megabytes}"
    elif policy == AllocatorPolicy.garbage_collection:
        threshold = getattr(plan, "allocator_gc_threshold", None)
        if threshold is None:
            raise WorkerProtocolError(
                "sealed allocator_policy 'garbage_collection' has no allocator_gc_threshold - "
                "refusing to silently run under the default allocator"
            )
        fragment = f"garbage_collection_threshold:{threshold}"
    else:  # a new AllocatorPolicy member without a worker implementation
        raise WorkerProtocolError(
            f"allocator_policy {policy.value!r} is not implemented by this worker - refusing to run "
            "rather than silently applying the default allocator"
        )
    # The sealed policy is authoritative: set EXACTLY its fragment, discarding any launcher-inherited
    # conf (which could otherwise collide with the sealed allocator or make the recorded evidence lie).
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = fragment
    return fragment


def run_worker(
    dispatch_line: str,
    *,
    runner_name: str,
    backend_id: str,
    environment_ref: Ref,
    corpus_root: str = ".",
    worker_wheel_sha256: str | None = None,
    out: Any = None,
) -> int:
    """Execute one dispatched run and stream it back. ``dispatch_line`` is the raw ``run_dispatch``
    JSON. Returns a process exit code (0 on a clean terminal — including a classified failure, which is
    a *result*, not a worker crash; non-zero only when the worker itself couldn't run the dispatch)."""
    from corpus_studio.platform.supervisor import execute_run  # noqa: PLC0415

    # CAPTURE the real stdout NOW, before running the trainer. The protocol channel is stdout, but the
    # trainer wraps trainer.train() in redirect_stdout(sys.stderr) (to keep tqdm/transformers off the
    # CLI's stdout) — so a live `sys.stdout` lookup inside the per-step sink would land on stderr, and
    # the parent (reading the stdout pipe) would see silence during training and false-kill a healthy
    # run as KERNEL_STALL. Binding the stream here makes every message reach the pipe regardless.
    stream = out if out is not None else sys.stdout

    correlation_id: str | None = None
    run_id = "unknown"
    applied_allocator_conf = "default"
    try:
        envelope = decode_worker_message(dispatch_line, expected_direction="core_to_worker")
        correlation_id = envelope.message_id
        if envelope.type != "run_dispatch":
            raise WorkerProtocolError(
                f"first core message must be 'run_dispatch', received {envelope.type!r}"
            )
        if envelope.correlation_id is not None:
            raise WorkerProtocolError("run_dispatch must not carry a correlation_id")
        parsed = parse_worker_body(envelope)
        if not isinstance(parsed, RunDispatchBody):  # pragma: no cover - map is canonical
            raise WorkerProtocolError("run_dispatch selected the wrong body contract")
        plan = parsed.plan
        run_id = parsed.run_id
        resume = parsed.resume
        # Refuse an id that cannot name a record directory BEFORE run_accepted. execute_run
        # raises ValueError for these ids, but that call sits after acceptance and outside
        # this handler, so a dispatch of ".." used to emit run_accepted and then crash.
        from corpus_studio.platform.supervisor import _sanitize_id  # noqa: PLC0415

        _sanitize_id(run_id)
        from corpus_studio.platform.planner import verify_run_plan_hash  # noqa: PLC0415

        if not verify_run_plan_hash(plan):
            raise ValueError("plan_hash does not match the canonical plan body")
        from corpus_studio.platform.execution_config import (  # noqa: PLC0415
            resolved_execution_binding,
            verify_runner_lane,
        )

        # The one sealed variant this dispatch executes. Its configuration hash is re-verified here
        # and echoed in run_accepted, so the parent can bind acceptance to the exact variant it
        # dispatched.
        binding = resolved_execution_binding(plan)
        if binding is not None and not binding.verify_configuration_hash():
            raise ValueError(
                "resolved execution configuration hash mismatch"
                if binding.label == "training"
                else f"resolved {binding.label} execution configuration hash mismatch"
            )
        verify_runner_lane(plan, runner_name)
        backend = get_worker_backend(backend_id)
        if backend is None:
            raise WorkerProtocolError(f"unknown worker backend {backend_id!r}")
        expected_backend_hash = backend_manifest_digest(backend)
        actual_backend_hash = plan.backend_ref.hash.value if plan.backend_ref.hash else None
        backend_hash_algo = plan.backend_ref.hash.algo if plan.backend_ref.hash else None
        if (
            plan.backend_ref.id != backend_id
            or backend_hash_algo != "sha256"
            or actual_backend_hash != expected_backend_hash
        ):
            raise WorkerProtocolError(
                "RunPlan backend_ref does not match this worker's backend manifest identity"
            )
        if plan.environment_ref != environment_ref:
            raise WorkerProtocolError(
                "RunPlan environment_ref does not match this worker's environment identity"
            )
        # Resolve + apply the sealed allocator policy to the process env BEFORE _build_runner imports
        # torch. A parameterized policy missing its sealed parameter (or an unimplemented policy) fails
        # closed here, surfaced as a clean run_rejected below rather than a silent downgrade to default.
        applied_allocator_conf = _apply_allocator_policy(plan)
    except (ValueError, KeyError, TypeError, WorkerProtocolError) as exc:
        _send(
            "run_rejected",
            FailureRecord(
                run_id=run_id,
                taxonomy=FailureTaxonomy.ENVIRONMENT_FAILURE,
                message=f"malformed or incompatible run_dispatch: {exc}",
            ),
            correlation_id=correlation_id,
            out=stream,
        )
        return 2

    # applied_allocator_conf was resolved+applied inside the validated block above (fail-closed there);
    # recorded here as evidence that the declared policy was executed (declared != executable).
    _send(
        "run_accepted",
        {
            "run_id": run_id,
            "pid": os.getpid(),
            "execution_configuration_hash": (
                binding.configuration_hash if binding is not None else None
            ),
            "applied_allocator_conf": applied_allocator_conf,
        },
        correlation_id=correlation_id,
        out=stream,
    )

    runner = _build_runner(runner_name, corpus_root=corpus_root)
    # Stream each RunEvent to the parent as it is produced (the sink runs synchronously inside
    # execute_run, so ordering + backpressure are preserved over the pipe). Each metric event is a
    # COMPLETED STEP — real progress — which is what resets the parent's silence timer; a hung training
    # thread emits none, so the parent times out and kills it (the point of the subprocess model).
    result = execute_run(
        plan,
        runner,
        run_id=run_id,
        sink=lambda event: _send(
            "event", event, correlation_id=correlation_id, out=stream
        ),
        resume=resume,
        worker_wheel_sha256=worker_wheel_sha256,
    )
    manifest = result.manifest
    outcome = (
        FailureTaxonomy.PASS
        if manifest.failure is None
        else manifest.failure.taxonomy
    )
    _send(
        "terminal_result",
        {
            "run_id": run_id,
            "outcome": outcome.value,
            "run_manifest": manifest.model_dump(mode="json"),
            "artifacts": [a.model_dump(mode="json") for a in result.artifacts],
            "failure": manifest.failure.model_dump(mode="json") if manifest.failure else None,
        },
        correlation_id=correlation_id,
        out=stream,
    )
    return 0


# Must stay in sync with runners.build_lane_runner - a routable lane the parser rejects is a dead runner
# no matter what the factory maps (the pretraining #810 dead-lane lesson). 'preference' (DPO),
# 'full_finetune', 'reward' (pairwise RM) and 'rollout' (on-policy RL) all route through
# build_lane_runner, so the subprocess parser must accept them too - required_runner_lane returns those
# names and the managed --subprocess path passes them straight to '--runner'. A regression test asserts
# every build_lane_runner lane parses here (test_platform_subprocess), so this set cannot silently drift.
_RUNNER_CHOICES = (
    "echo",
    "cpu_toy",
    "training",
    "preference",
    "full_finetune",
    "reward",
    "rollout",
    "pretraining",
    "pretraining_cpu_toy",
)


def _build_arg_parser() -> Any:
    """The worker CLI parser. Extracted from ``main`` so the accepted ``--runner`` lanes are unit
    testable: a lane the parser rejects is a dead runner no matter what ``_build_runner`` maps, which is
    exactly how the pretraining subprocess lane shipped broken (argparse ``invalid choice`` before
    ``run_worker`` ever ran)."""
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="corpus-studio-worker")
    parser.add_argument("--runner", default="echo", choices=list(_RUNNER_CHOICES))
    parser.add_argument("--backend-id", required=True)
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--environment-hash")
    # Anchors a pretraining plan's relative shard locations against a corpus directory (the process CWD
    # by default). Absolute shard paths ignore it; the other lanes ignore it entirely.
    parser.add_argument("--corpus-root", default=".")
    return parser


def _ensure_utf8_protocol_stdio() -> None:
    """Pin the protocol channel to UTF-8 before a single frame is read or written.

    The parent spawns this worker with ``encoding="utf-8"`` and writes the ``run_dispatch`` line as
    UTF-8, but a child process's ``sys.stdin`` / ``sys.stdout`` default to the process locale
    encoding, which is cp1252 on a stock Windows host. Any non-ASCII byte in the dispatch then
    decodes to U+FFFD and the plan's ``configuration_hash`` stops matching its body, so the run is
    refused for TAMPERING when nothing tampered with it. The backend manifest's ``display_name``
    already carries U+00B7, and a run under an accented or CJK user-profile path carries more. Five
    byte values undefined in cp1252 are worse still: they raise ``UnicodeDecodeError`` outright and
    kill the worker after its ``hello`` with no diagnosis at all.

    Safe no-op where a stream does not support reconfigure (test capture buffers), mirroring
    ``cli._ensure_utf8_stdio``. This lives in ``main`` rather than the ``__main__`` entrypoint so
    every caller gets it, including the in-process test fixtures that pass ``out=None``.
    """
    for stream in (sys.stdin, sys.stdout):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            # Already-buffered or non-reconfigurable stream. The parent's own UTF-8 pipe plus
            # PYTHONIOENCODING in the worker environment remain in force.
            pass


def main(out: TextIO | None = None) -> None:
    """CLI entrypoint: read the single ``run_dispatch`` line from stdin and run it. Invoked as
    ``python -m corpus_studio.platform.worker --runner <name>`` by the subprocess supervisor. ``out`` is
    the protocol stream: the ``__main__`` entrypoint binds a PRIVATE-fd stream (so trainer output on fd 1
    cannot corrupt the framed protocol); callers/tests that pass ``None`` use ``sys.stdout``."""
    _ensure_utf8_protocol_stdio()
    args = _build_arg_parser().parse_args()

    environment_ref = Ref(
        id=args.environment_id,
        hash=HashRef(value=args.environment_hash) if args.environment_hash else None,
    )
    backend = get_worker_backend(args.backend_id)
    if backend is None:
        _send(
            "failure",
            FailureRecord(
                taxonomy=FailureTaxonomy.ENVIRONMENT_FAILURE,
                message=f"unknown worker backend {args.backend_id!r}",
            ),
            out=out,
        )
        raise SystemExit(2)
    _send(
        "hello",
        HelloBody(
            worker_id=f"{args.backend_id}-{os.getpid()}",
            backend=backend,
            environment_ref=environment_ref,
        ),
        out=out,
    )

    dispatch_line = sys.stdin.readline()
    if not dispatch_line.strip():
        _send(
            "run_rejected",
            FailureRecord(
                run_id="unknown",
                taxonomy=FailureTaxonomy.ENVIRONMENT_FAILURE,
                message="no run_dispatch received on stdin",
            ),
            out=out,
        )
        raise SystemExit(2)
    raise SystemExit(
        run_worker(
            dispatch_line,
            runner_name=args.runner,
            backend_id=args.backend_id,
            environment_ref=environment_ref,
            corpus_root=args.corpus_root,
            # The sealed wheel sha256 arrives via an env var (set by the control plane), NOT an argv
            # option, so a pre-hardening worker whose arg parser lacks it is never broken - it just
            # does not read the variable. Bound into any checkpoint + verified on resume.
            worker_wheel_sha256=os.environ.get("CORPUS_STUDIO_WORKER_WHEEL_SHA256"),
            out=out,
        )
    )


def _bind_protocol_stream() -> TextIO:
    """Move the framed worker protocol OFF fd 1 onto a private duplicate and point fd 1 at stderr, so NO
    trainer output can inject a byte into the protocol the parent parses - not a Python ``sys.stdout``
    write (a Python-level ``redirect_stdout`` already catches those) and CRUCIALLY not a native/C write
    straight to fd 1 (tokenizer training, some transformers / bitsandbytes paths), which no Python-level
    redirect can catch. The parent still reads the protocol on the worker's stdout pipe, now fed by the
    private duplicate; every other fd-1 write lands on stderr, which the parent already captures."""
    import os  # noqa: PLC0415

    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)  # every write to fd 1 for the rest of the process now lands on stderr
    # Line-buffered so each newline-framed protocol message is delivered promptly (belt-and-suspenders
    # with _send's explicit flush), never batched behind an implementation-default block buffer.
    # newline="" so a frame terminator stays a single LF on every platform. In text mode Windows
    # would translate it to CRLF, which the parent's universal-newline read happens to tolerate but
    # which makes the protocol's on-the-wire bytes host-dependent for identical messages.
    return os.fdopen(protocol_fd, "w", encoding="utf-8", newline="", buffering=1, closefd=True)


if __name__ == "__main__":
    main(out=_bind_protocol_stream())
