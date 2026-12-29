# Corpus Studio — Tauri + React shell

A cross-platform client over the platform's **language-neutral contracts**. This is the target
production UI (see [`docs/design/`](../../docs/design/)). The WPF/Avalonia desktop prototype was
removed (#545); this client consumes the **same design tokens** and the **same JSON-Schema
contracts** the engine emits.

## Architecture

```
engine (Python)  ──JSON-Schema contracts──►  TS types  ──►  React UI
  platform-*                docs/contracts/    src/contracts/   src/components/
  CLI (stdout=JSON)     (single source of truth, generated)
```

- **Contract-first.** `src/contracts/*.ts` is **generated** from `docs/contracts/*.schema.json` (the
  schemas the engine emits via `corpus-studio platform-schemas`). Regenerate with
  `npm run gen:contracts` — never hand-edit them. CI diffs the regenerated output to catch drift.
- **Nocturne tokens.** `src/theme/nocturne.css` is the web half of
  [`docs/design/nocturne-tokens.json`](../../docs/design/nocturne-tokens.json) — the same token set
  the former Avalonia head consumed as brushes (the desktop head was removed, #545). Theme = a
  `data-theme` swap (dark / light).
- **Engine as the source of truth.** The Tauri commands in `src-tauri/src/lib.rs` shell out to
  `corpus-studio platform-*` and return the parsed contract. The shell contains **no platform logic**.

## What it renders

The **run lifecycle** — profile → plan → predicted-fit → run — from real contract data: the host +
proven capabilities, the resolved `RunPlan` (with the Blackwell → math note), the **predicted**
  `FitClassification` (honestly labeled *not measured*; a WDDM spill is distinguished from an OOM),
  the sealed effective attention kernel/device map/configuration hash, and the run's `RunManifest` +
  `RunEvent` stream. Live planning requires an immutable Hub model revision. The committed
  `src/platform/sample.json` is a pre-Phase-9B engine snapshot retained as migration evidence; the UI
  labels it `legacy plan - regenerate before execution` instead of treating it as current proof.

## Develop

```bash
npm ci
npm run gen:contracts   # regenerate TS types from docs/contracts (committed; run after a contract change)
npm run typecheck       # tsc --noEmit
npm run build           # tsc + vite build (the CI-gated frontend build)
npm test                # unit and component tests (Vitest; needs Node 22.22.2+ or 24.15+)
npm run dev             # vite dev server on :1420

# Desktop shell (needs the pinned Rust 1.92.0 toolchain + a WebView runtime):
# rustup reads rust-toolchain.toml at the repo root from this directory and from src-tauri.
npm run tauri dev       # run the Tauri window
npm run tauri build     # bundle the desktop app
```

## Tests

`npm test` runs every `src/**/*.test.ts(x)` file once in a simulated page (`npm run test:watch` reruns
on change). There is no engine in these tests: `src/test/tauri.ts` stands in for the Tauri bridge, and
a test calls `setTauri({ command: handler })` to act as the desktop app, or leaves it out to act as a
plain browser. Shared engine replies are in `src/test/fixtures.ts`. The Rust side is tested with
`cargo test --locked` in `src-tauri/`. CI runs the Rust tests; it does not run `npm test` yet (#520).

## Status

The contract → TS → Nocturne-React pipeline and live probe → immutable-revision plan flow are wired.
The lifecycle view displays the effective kernel, explicit device map, and nested execution hash, and
warns on legacy plans. The Tauri shell remains a thin CLI client; live run streaming/cancellation and
the remaining Studio screen port are future work.
