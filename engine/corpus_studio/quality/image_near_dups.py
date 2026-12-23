"""Report-only three-tier image near-duplicate and flip-pair detection (#976).

Pillow-only (no numpy, no imagehash). Pillow is imported lazily through
corpus_studio.quality.images._require_pillow so importing this module pulls no image
library unless image near-dup detection actually runs.

Three tiers:
1. exact: SHA-256 of decoded RGBA bytes with fully transparent pixels (a == 0) normalized
   to (0, 0, 0, 0), keyed with (width, height).
2. canonical: pixel-art canonical form reduced to its native grid via the integer-scale
   detector in quality/images.py, then transparency-normalized RGBA SHA-256.
3. near_dup: dHash-16 (17x16 grayscale -> 256-bit horizontal difference hash) computed on
   the native grid composited over a fixed opaque background, clustered via union-find at
   Hamming distance <= max_distance.

Flip pairs (horizontal mirror on the native grid):
- Reported explicitly via flip_of and NOT counted in duplicate_count (so they do not
  penalize the debt grade as duplicates).
- Share one stable split group_id with their mirror partner so grouped splitting (#955)
  keeps both orientations in the same split partition.

Scope and limitations (documented explicitly):
- DEFAULT_DHASH_DISTANCE = 20 is a provisional default calibrated on toy data only.
- Palette swaps are treated as distinct (by design, e.g. recolored sprites).
- 1-pixel shifts and sprite-sheet slices are out of scope.
- Report-only: this module never removes or modifies files.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from corpus_studio.quality.images import _detect_integer_scale, _require_pillow

ALGORITHM_VERSION = "image-near-dup-v1"
# Provisional default calibrated on toy data only; callers may override via config / CLI.
DEFAULT_DHASH_DISTANCE = 20
_COMPOSITE_BG = (128, 128, 128, 255)
_SCOPE_LIMITATIONS = (
    "DEFAULT_DHASH_DISTANCE=20 is provisional (calibrated on toy data only).",
    "Palette swaps are treated as distinct.",
    "1-pixel shifts and sprite-sheet slices are out of scope.",
)


class ImageNearDupCluster(BaseModel):
    """One union-find cluster of duplicate/near-duplicate images (size >= 2)."""

    cluster_id: str
    group_id: str
    tier: Literal["exact", "canonical", "near_dup"]
    members: list[str]
    max_hamming_distance: int = 0


class ImageFlipPair(BaseModel):
    """An image detected as a horizontal mirror of another image (not counted as a dup)."""

    key: str
    flip_of: str
    group_id: str
    tier: Literal["canonical", "near_dup"]
    hamming_distance: int = 0


class ImageNearDupReport(BaseModel):
    """Report-only near-dup and flip-pair analysis over inspected images."""

    algorithm_version: str = ALGORITHM_VERSION
    dhash_distance_threshold: int = DEFAULT_DHASH_DISTANCE
    images_analyzed: int = 0
    exact_duplicate_count: int = 0
    canonical_duplicate_count: int = 0
    near_duplicate_count: int = 0
    duplicate_count: int = 0
    flip_pair_count: int = 0
    clusters: list[ImageNearDupCluster] = Field(default_factory=list)
    flip_pairs: list[ImageFlipPair] = Field(default_factory=list)
    # Maps every analyzed image key -> stable sha256 split group_id (shared by dup clusters AND flip pairs).
    group_ids: dict[str, str] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=lambda: list(_SCOPE_LIMITATIONS))


class _UnionFind:
    def __init__(self, keys: Sequence[str]) -> None:
        self._parent: dict[str, str] = {k: k for k in keys}

    def find(self, x: str) -> str:
        root = x
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[x] != root:
            nxt = self._parent[x]
            self._parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def _stable_id(prefix: str, members: Sequence[str]) -> str:
    payload = f"{ALGORITHM_VERSION}:{prefix}:" + chr(0).join(sorted(members))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalize_transparent_rgba(image: Any, image_module: Any) -> Any:
    """Convert to RGBA and zero RGB channels for every fully transparent pixel (a == 0)."""
    rgba = image.convert("RGBA")
    raw = bytearray(rgba.tobytes())
    for i in range(0, len(raw), 4):
        if raw[i + 3] == 0:
            raw[i] = 0
            raw[i + 1] = 0
            raw[i + 2] = 0
    return image_module.frombytes("RGBA", rgba.size, bytes(raw))


def _rgba_sha256(rgba: Any) -> str:
    w, h = rgba.size
    h_obj = hashlib.sha256()
    h_obj.update(f"{w}x{h}:".encode("ascii"))
    h_obj.update(rgba.tobytes())
    return h_obj.hexdigest()


def _composite_fixed_bg(rgba: Any, image_module: Any) -> Any:
    bg = image_module.new("RGBA", rgba.size, _COMPOSITE_BG)
    return image_module.alpha_composite(bg, rgba)


def _dhash16(rgba: Any, image_module: Any) -> int:
    """256-bit horizontal dHash-16 on the image composited over a fixed opaque background."""
    composited = _composite_fixed_bg(rgba, image_module).convert("L")
    resample = getattr(getattr(image_module, "Resampling", image_module), "BILINEAR")
    resized = composited.resize((17, 16), resample)
    pixels = resized.tobytes()
    bits = 0
    for y in range(16):
        row_offset = y * 17
        for x in range(16):
            bits = (bits << 1) | (1 if pixels[row_offset + x] > pixels[row_offset + x + 1] else 0)
    return bits


def _palette_signature(rgba: Any) -> tuple[tuple[int, int, int, int], ...] | None:
    """Compact sorted palette for small-palette pixel art (<= 32 colors), else None."""
    colors = rgba.getcolors(maxcolors=32)
    if colors is None:
        return None
    return tuple(sorted(color for _count, color in colors))


def _is_palette_swap(
    rgba_a: Any, pal_a: tuple[tuple[int, int, int, int], ...] | None,
    rgba_b: Any, pal_b: tuple[tuple[int, int, int, int], ...] | None,
) -> bool:
    """Detect a pure palette swap on small-palette pixel art so recolored sprites stay distinct."""
    if pal_a is None or pal_b is None or pal_a == pal_b:
        return False
    if rgba_a.size != rgba_b.size:
        return False
    set_a, set_b = set(pal_a), set(pal_b)
    opaque_a = {c for c in set_a if c[3] > 0}
    opaque_b = {c for c in set_b if c[3] > 0}
    if not opaque_a or not opaque_b:
        return False
    overlap = len(opaque_a & opaque_b) / max(len(opaque_a), len(opaque_b))
    return overlap < 0.5


def analyze_image_near_dups(
    items: Sequence[tuple[str, Path]],
    *,
    max_distance: int = DEFAULT_DHASH_DISTANCE,
) -> ImageNearDupReport:
    """Analyze contained image paths for exact, canonical, near-dup clusters and flip pairs.

    Each element of items is (key, resolved_path) where resolved_path MUST already
    have passed resolve_contained_path. Never removes or modifies any files.
    """
    if max_distance < 0:
        raise ValueError("max_distance must be 0 or greater")
    if not items:
        return ImageNearDupReport(dhash_distance_threshold=max_distance)

    image_module = _require_pillow()
    flip_lr = getattr(getattr(image_module, "Transpose", image_module), "FLIP_LEFT_RIGHT")

    keys: list[str] = []
    exact_hash: dict[str, str] = {}
    canonical_hash: dict[str, str] = {}
    flipped_canonical_hash: dict[str, str] = {}
    dhash: dict[str, int] = {}
    flipped_dhash: dict[str, int] = {}
    native_rgba: dict[str, Any] = {}
    palettes: dict[str, tuple[tuple[int, int, int, int], ...] | None] = {}

    for key, path in items:
        with image_module.open(path) as img:
            img.load()
            norm = _normalize_transparent_rgba(img, image_module)
            e_hash = _rgba_sha256(norm)

            scale = _detect_integer_scale(norm, image_module)
            if scale > 1:
                w, h = norm.size
                native = norm.resize((w // scale, h // scale), image_module.NEAREST)
            else:
                native = norm
            c_hash = _rgba_sha256(native)
            flipped = native.transpose(flip_lr)
            fc_hash = _rgba_sha256(flipped)

            keys.append(key)
            exact_hash[key] = e_hash
            canonical_hash[key] = c_hash
            flipped_canonical_hash[key] = fc_hash
            dhash[key] = _dhash16(native, image_module)
            flipped_dhash[key] = _dhash16(flipped, image_module)
            native_rgba[key] = native
            palettes[key] = _palette_signature(native)

    dup_uf = _UnionFind(keys)
    split_uf = _UnionFind(keys)
    edge_tier: dict[tuple[str, str], Literal["exact", "canonical", "near_dup"]] = {}
    edge_dist: dict[tuple[str, str], int] = {}

    n = len(keys)
    for i in range(n):
        ka = keys[i]
        for j in range(i + 1, n):
            kb = keys[j]
            if exact_hash[ka] == exact_hash[kb]:
                dup_uf.union(ka, kb)
                split_uf.union(ka, kb)
                edge_tier[(ka, kb)] = "exact"
                edge_dist[(ka, kb)] = 0
            elif canonical_hash[ka] == canonical_hash[kb]:
                dup_uf.union(ka, kb)
                split_uf.union(ka, kb)
                edge_tier[(ka, kb)] = "canonical"
                edge_dist[(ka, kb)] = 0
            else:
                dist = (dhash[ka] ^ dhash[kb]).bit_count()
                if dist <= max_distance and not _is_palette_swap(
                    native_rgba[ka], palettes[ka], native_rgba[kb], palettes[kb]
                ):
                    dup_uf.union(ka, kb)
                    split_uf.union(ka, kb)
                    edge_tier[(ka, kb)] = "near_dup"
                    edge_dist[(ka, kb)] = dist

    # Detect horizontal flip pairs between distinct dup clusters (reported as flip_of, NOT dups,
    # and unioned into split_uf so both images share one split group_id for #955).
    flip_pairs_raw: list[tuple[str, str, Literal["canonical", "near_dup"], int]] = []
    seen_flip_keys: set[str] = set()
    for i in range(n):
        ka = keys[i]
        for j in range(i + 1, n):
            kb = keys[j]
            if dup_uf.find(ka) == dup_uf.find(kb):
                continue
            if kb in seen_flip_keys:
                continue
            if canonical_hash[ka] == flipped_canonical_hash[kb]:
                split_uf.union(ka, kb)
                flip_pairs_raw.append((kb, ka, "canonical", 0))
                seen_flip_keys.add(kb)
            else:
                fdist = (dhash[ka] ^ flipped_dhash[kb]).bit_count()
                if fdist <= max_distance and not _is_palette_swap(
                    native_rgba[ka], palettes[ka], native_rgba[kb], palettes[kb]
                ):
                    split_uf.union(ka, kb)
                    flip_pairs_raw.append((kb, ka, "near_dup", fdist))
                    seen_flip_keys.add(kb)

    split_groups_map: dict[str, list[str]] = {}
    for k in keys:
        split_groups_map.setdefault(split_uf.find(k), []).append(k)
    group_ids: dict[str, str] = {}
    for members in split_groups_map.values():
        gid = _stable_id("group", members)
        for m in members:
            group_ids[m] = gid

    dup_groups_map: dict[str, list[str]] = {}
    for k in keys:
        dup_groups_map.setdefault(dup_uf.find(k), []).append(k)

    clusters: list[ImageNearDupCluster] = []
    exact_dup_count = 0
    canonical_dup_count = 0
    near_dup_count = 0
    tier_rank = {"exact": 0, "canonical": 1, "near_dup": 2}

    for members in dup_groups_map.values():
        if len(members) < 2:
            continue
        sorted_members = sorted(members)
        member_set = set(sorted_members)
        cluster_tier: Literal["exact", "canonical", "near_dup"] = "exact"
        max_hd = 0
        for (ka, kb), t in edge_tier.items():
            if ka in member_set and kb in member_set:
                if tier_rank[t] > tier_rank[cluster_tier]:
                    cluster_tier = t
                if edge_dist[(ka, kb)] > max_hd:
                    max_hd = edge_dist[(ka, kb)]

        dups_in_cluster = len(sorted_members) - 1
        if cluster_tier == "exact":
            exact_dup_count += dups_in_cluster
        elif cluster_tier == "canonical":
            canonical_dup_count += dups_in_cluster
        else:
            near_dup_count += dups_in_cluster

        clusters.append(
            ImageNearDupCluster(
                cluster_id=_stable_id("cluster", sorted_members),
                group_id=group_ids[sorted_members[0]],
                tier=cluster_tier,
                members=sorted_members,
                max_hamming_distance=max_hd,
            )
        )

    clusters.sort(key=lambda c: (tier_rank[c.tier], -len(c.members), c.cluster_id))
    flip_pairs = [
        ImageFlipPair(
            key=kb,
            flip_of=ka,
            group_id=group_ids[kb],
            tier=ftier,
            hamming_distance=fdist,
        )
        for kb, ka, ftier, fdist in sorted(flip_pairs_raw, key=lambda x: (x[1], x[0]))
    ]

    return ImageNearDupReport(
        algorithm_version=ALGORITHM_VERSION,
        dhash_distance_threshold=max_distance,
        images_analyzed=len(keys),
        exact_duplicate_count=exact_dup_count,
        canonical_duplicate_count=canonical_dup_count,
        near_duplicate_count=near_dup_count,
        duplicate_count=exact_dup_count + canonical_dup_count + near_dup_count,
        flip_pair_count=len(flip_pairs),
        clusters=clusters,
        flip_pairs=flip_pairs,
        group_ids=group_ids,
    )
