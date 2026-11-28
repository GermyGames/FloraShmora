#!/usr/bin/env python3
"""
examples/phyllotaxis_fern.py — Golden-angle (137.508°) phyllotaxis fern rosette
and L-system flowering shrub generator using FloraShmora.

Generates:
  1. output/PhyllotaxisFern/PhyllotaxisFern.glb  (22 arched golden-angle fronds, ~260 tris)
  2. output/FloweringShrub/FloweringShrub.glb   (L-system woody stems + foliage + blossom heads, ~340 tris)

Usage:
  python examples/phyllotaxis_fern.py
  python scripts/inspect_flora.py output/PhyllotaxisFern/PhyllotaxisFern.glb --out output/PhyllotaxisFern/PhyllotaxisFern_preview.png --budget 300
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.flora_builder import (
    FloraMeshBuilder,
    generate_lsystem_skeleton,
    phyllotaxis_points,
)


def build_phyllotaxis_fern(
    output_path: str | Path = "output/PhyllotaxisFern/PhyllotaxisFern.glb",
    frond_count: int = 22,
    max_frond_length: float = 0.78,
    max_frond_width: float = 0.17,
) -> Path:
    builder = FloraMeshBuilder()

    builder.add_foliage_cluster(
        center=(0.0, 0.0, 0.02),
        radii=(0.11, 0.11, 0.06),
        subdivisions=0,
        wind_weight=0.0,
        part_id=0.0,
        noise_amount=0.04,
        seed=5,
    )

    spirals = phyllotaxis_points(
        count=frond_count,
        max_radius=0.09,
        cup_height=0.07,
        cup_power=1.3,
        start_tilt_deg=16.0,
        end_tilt_deg=74.0,
    )

    for pos, azimuth, tilt, t in spirals:
        scale = 0.48 + 0.52 * math.sin(math.pi * (0.25 + 0.65 * t))
        length = max_frond_length * scale
        width = max_frond_width * (0.65 + 0.35 * t)
        droop = 0.08 + 0.24 * (t ** 1.4)

        builder.add_blade_frond(
            origin=pos,
            azimuth_rad=azimuth,
            tilt_rad=tilt,
            length=length,
            width=width,
            arch_droop=droop,
            segments=3,
            wind_weight=0.65 + 0.35 * t,
            part_id=0.5,
        )

    return builder.export_glb(output_path, ao_strength=0.68)


def build_flowering_shrub(
    output_path: str | Path = "output/FloweringShrub/FloweringShrub.glb",
    seed: int = 19,
) -> Path:
    skel = generate_lsystem_skeleton(
        axiom="FA",
        rules={
            "A": "[&FA]////[&FA]////[&FA]",
            "F": "S//F",
            "S": "F",
        },
        iterations=3,
        step_length=0.26,
        step_decay=0.82,
        angle_deg=32.0,
        tropism_vec=(0.0, 0.0, 0.16),
        base_radius=0.055,
        tip_radius=0.012,
        seed=seed,
        jitter_deg=5.0,
    )

    builder = FloraMeshBuilder()
    builder.add_skeleton_branches(skel, radial_segments=4, part_id=0.0)

    max_p = max(1e-6, max(n.path_dist for n in skel.nodes))
    tips = [n for n in skel.nodes if n.is_tip]

    for idx, tip in enumerate(tips):
        wind_w = float(np.clip((tip.path_dist / max_p) ** 1.25, 0.25, 1.0))

        builder.add_foliage_cluster(
            center=tip.pos,
            radii=(0.24, 0.24, 0.18),
            subdivisions=0,
            wind_weight=wind_w,
            part_id=0.5,
            noise_amount=0.08,
            seed=200 + idx,
        )

        if idx % 2 == 0:
            bloom_center = tip.pos + np.array([0.0, 0.0, 0.14])
            petals = phyllotaxis_points(
                count=5,
                max_radius=0.03,
                cup_height=0.02,
                start_tilt_deg=42.0,
                end_tilt_deg=62.0,
            )
            for p_off, az, tilt, _ in petals:
                builder.add_blade_frond(
                    origin=bloom_center + p_off,
                    azimuth_rad=az,
                    tilt_rad=tilt,
                    length=0.14,
                    width=0.075,
                    arch_droop=0.03,
                    segments=2,
                    wind_weight=min(1.0, wind_w + 0.08),
                    part_id=1.0,
                )

    return builder.export_glb(output_path, ao_strength=0.62)


if __name__ == "__main__":
    fern_out = build_phyllotaxis_fern()
    print(f"Generated {fern_out} successfully.")

    shrub_out = build_flowering_shrub()
    print(f"Generated {shrub_out} successfully.")
