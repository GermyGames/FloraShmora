#!/usr/bin/env python3
"""
examples/stylized_oak.py — Stylized low-poly hero oak tree generated via 3D
space colonization with flared surface roots, bent-normal foliage clusters,
and baked RGBA wind/flutter/ID/AO vertex colors.

Usage:
  python examples/stylized_oak.py
  python scripts/inspect_flora.py output/StylizedOak/StylizedOak.glb --out output/StylizedOak/StylizedOak_preview.png --budget 800
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.flora_builder import FloraMeshBuilder, generate_space_colonization


def build_stylized_oak(
    output_path: str | Path = "output/StylizedOak/StylizedOak.glb",
    trunk_height: float = 1.65,
    crown_center: tuple[float, float, float] = (0.0, 0.0, 2.75),
    crown_radii: tuple[float, float, float] = (1.65, 1.55, 1.15),
    attractor_count: int = 210,
    seed: int = 24,
) -> Path:
    skel = generate_space_colonization(
        trunk_height=trunk_height,
        crown_center=crown_center,
        crown_radii=crown_radii,
        attractor_count=attractor_count,
        step_length=0.28,
        influence_radius=1.25,
        kill_radius=0.38,
        upward_bias=0.14,
        max_iterations=75,
        tip_radius=0.024,
        add_roots=True,
        root_count=6,
        root_spread=0.95,
        root_depth=0.24,
        seed=seed,
    )

    builder = FloraMeshBuilder()
    builder.add_skeleton_branches(skel, radial_segments=5, part_id=0.0)

    rng = np.random.default_rng(seed)
    max_path = max(1e-6, max(n.path_dist for n in skel.nodes))

    canopy_anchors = [
        n for n in skel.nodes
        if not n.is_root and n.pos[2] >= trunk_height * 0.92 and (n.is_tip or n.idx % 3 == 0)
    ]

    for idx, node in enumerate(canopy_anchors):
        wind_w = float(np.clip((node.path_dist / max_path) ** 1.35, 0.15, 1.0))
        scale_xy = rng.uniform(0.46, 0.64)
        scale_z = scale_xy * rng.uniform(0.68, 0.82)

        builder.add_foliage_cluster(
            center=node.pos,
            radii=(scale_xy, scale_xy, scale_z),
            subdivisions=1,
            wind_weight=wind_w,
            part_id=0.5,
            noise_amount=0.09,
            seed=seed * 100 + idx,
        )

        if builder.triangle_count >= 720:
            break

    return builder.export_glb(output_path, ao_strength=0.72)


if __name__ == "__main__":
    out = build_stylized_oak()
    print(f"Generated {out} successfully.")
