#!/usr/bin/env python3
"""
examples/bush_set.py — Set of 3 distinctly styled and colored botanical bushes
built with FloraShmora's spline-welded branching, 3D leaf/conifer sprays,
blossom/berry accents, volumetric sky-ray AO, projected normals, and embedded
`florashmora_palette` color metadata.

Generates:
  1. output/AzaleaBlossomBush/AzaleaBlossomBush.glb  (Rounded emerald garden dome + coral-rose blossoms)
  2. output/AutumnBurningBush/AutumnBurningBush.glb  (Upright airy vase shrub + crimson-to-gold autumn foliage)
  3. output/AlpineJuniperBush/AlpineJuniperBush.glb  (Low sprawling alpine juniper + silvery-teal plumes & blue berries)

Usage:
  python florashmora.py run examples/bush_set.py --budget 6000
  python examples/bush_set.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.flora_builder import BranchSkeleton, FloraMeshBuilder


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _build_shrub_roots(
    root_angles: Sequence[float],
    collar_radius: float,
    spread_scale: float = 1.0,
    seed: int = 10,
) -> BranchSkeleton:
    """Create shallow ground-hugging surface roots emerging cleanly at Z ≈ 0."""
    rng = np.random.default_rng(seed)
    roots = BranchSkeleton()

    for base_az in root_angles:
        r0_dist = collar_radius * rng.uniform(0.45, 0.58)
        r1_dist = r0_dist + 0.14 * spread_scale * rng.uniform(0.85, 1.15)
        r2_dist = r1_dist + 0.18 * spread_scale * rng.uniform(0.85, 1.15)

        az1 = base_az + rng.uniform(-0.14, 0.14)
        az2 = az1 + rng.uniform(-0.18, 0.18)

        p0 = (r0_dist * math.cos(base_az), r0_dist * math.sin(base_az), rng.uniform(0.01, 0.03))
        p1 = (r1_dist * math.cos(az1), r1_dist * math.sin(az1), rng.uniform(0.00, 0.02))
        p2 = (r2_dist * math.cos(az2), r2_dist * math.sin(az2), rng.uniform(-0.12, -0.09))

        n0 = roots.add_node(p0, parent=None, radius=collar_radius * 0.42, is_root=True)
        n1 = roots.add_node(p1, parent=n0, radius=collar_radius * 0.24, is_root=True)
        n2 = roots.add_node(p2, parent=n1, radius=max(0.012, collar_radius * 0.08), is_root=True)
        roots.nodes[n2].is_tip = True

    return roots


def build_azalea_blossom_bush(
    output_path: str | Path = "output/AzaleaBlossomBush/AzaleaBlossomBush.glb",
    seed: int = 401,
) -> Path:
    """Rounded lush garden azalea mound with glossy emerald leaves and coral-rose blossoms."""
    rng = np.random.default_rng(seed)
    aerial = BranchSkeleton()

    n0 = aerial.add_node((0.0, 0.0, -0.10), parent=None, radius=0.095, is_root=True)
    n1 = aerial.add_node((0.0, 0.0, 0.14), parent=n0, radius=0.078, is_root=False)

    stem_count = 8
    lobe_centers: List[np.ndarray] = []
    twig_anchors: List[Tuple[int, np.ndarray, np.ndarray, bool]] = []

    for i in range(stem_count):
        az = (2.0 * math.pi * i / stem_count) + rng.uniform(-0.18, 0.18)
        el1 = math.radians(rng.uniform(38.0, 62.0))
        len1 = rng.uniform(0.32, 0.42)
        d1 = np.array([math.cos(el1) * math.cos(az), math.cos(el1) * math.sin(az), math.sin(el1)])
        p1 = aerial.nodes[n1].pos + d1 * len1
        s1 = aerial.add_node(p1, parent=n1, radius=0.038)

        # Fork each stem into 2-3 rounded dome sub-twigs
        n_forks = 3 if i % 2 == 0 else 2
        for f_i in range(n_forks):
            f_off = (f_i - 0.5 * (n_forks - 1)) * 0.48
            az_f = az + f_off + rng.uniform(-0.10, 0.10)
            el2 = math.radians(rng.uniform(22.0, 56.0) + (12.0 if f_i == 1 else 0.0))
            len2 = rng.uniform(0.28, 0.38)
            d2 = np.array([math.cos(el2) * math.cos(az_f), math.cos(el2) * math.sin(az_f), math.sin(el2)])
            p2 = p1 + d2 * len2
            p2[2] = max(0.32, p2[2])
            s2 = aerial.add_node(p2, parent=s1, radius=0.022)
            twig_anchors.append((s2, p2, d2, False))

            # Extend outer terminal shoot
            az_t = az_f + rng.uniform(-0.18, 0.18)
            el3 = math.radians(rng.uniform(16.0, 48.0))
            len3 = rng.uniform(0.24, 0.34)
            d3 = np.array([math.cos(el3) * math.cos(az_t), math.cos(el3) * math.sin(az_t), math.sin(el3)])
            p3 = p2 + d3 * len3
            p3[2] = max(0.34, p3[2])
            s3 = aerial.add_node(p3, parent=s2, radius=0.012)
            aerial.nodes[s3].is_tip = True
            twig_anchors.append((s3, p3, d3, True))
            lobe_centers.append(p3.copy())

    # Add 2 central high crown shoots for a full rounded dome crest
    for c_ang in (45.0, 225.0):
        az_c = math.radians(c_ang)
        d_c = _unit(np.array([0.28 * math.cos(az_c), 0.28 * math.sin(az_c), 0.95]))
        p_mid = aerial.nodes[n1].pos + d_c * 0.52
        sc1 = aerial.add_node(p_mid, parent=n1, radius=0.032)
        p_top = p_mid + _unit(d_c + np.array([0.12 * math.cos(az_c + 0.8), 0.12 * math.sin(az_c + 0.8), 0.35])) * 0.42
        sc2 = aerial.add_node(p_top, parent=sc1, radius=0.014)
        aerial.nodes[sc2].is_tip = True
        twig_anchors.append((sc2, p_top, d_c, True))
        lobe_centers.append(p_top.copy())

    aerial.finalize_topology(tip_radius=0.013, pipe_exponent=2.2, root_flare_scale=1.38, root_flare_height=0.36)
    aerial.nodes[n0].radius = max(0.11, aerial.nodes[n1].radius * 1.25)

    root_angles = [(2.0 * math.pi * k / 5.0) + float(rng.uniform(-0.20, 0.20)) for k in range(5)]
    roots = _build_shrub_roots(root_angles, collar_radius=float(aerial.nodes[n0].radius), spread_scale=0.95, seed=seed + 11)

    builder = FloraMeshBuilder()
    builder.set_palette(
        bark=(96, 70, 56),
        foliage=(44, 122, 72),
        foliage_tip=(96, 178, 96),
        bloom=(246, 98, 148),
    )

    builder.add_welded_skeleton_branches(
        aerial, min_radial_segments=4, max_radial_segments=7, subdivisions_per_segment=1,
        part_id=0.0, pin_z_height=0.16, flute_angles=root_angles, flute_strength=0.28, flute_height=0.35, bark_roughness=0.025, seed=seed,
    )
    builder.add_welded_skeleton_branches(
        roots, min_radial_segments=4, max_radial_segments=5, subdivisions_per_segment=1,
        part_id=0.0, pin_z_height=0.16, bark_roughness=0.02, seed=seed + 1,
    )

    canopy_center = np.array([0.0, 0.0, 0.68], dtype=np.float64)
    twig_anchors.sort(key=lambda t: (0 if t[3] else 1, -t[1][2]))

    # Dress twigs with broad cupped emerald leaf sprays
    blossom_sites: List[Tuple[np.ndarray, float]] = []
    for idx, (_, pos, t_dir, is_tip) in enumerate(twig_anchors):
        if builder.triangle_count > 4150:
            break
        leaf_cnt = int(rng.integers(14, 18)) if is_tip else int(rng.integers(10, 13))
        h_w = float(np.clip((pos[2] - 0.15) / 1.15, 0.25, 0.96))
        builder.add_leaf_spray(
            origin=pos,
            twig_dir=t_dir,
            canopy_center=canopy_center,
            leaf_count=leaf_cnt,
            spray_radius=float(rng.uniform(0.22, 0.30)),
            leaf_length=float(rng.uniform(0.19, 0.24)),
            leaf_width=float(rng.uniform(0.11, 0.145)),
            wind_weight=h_w,
            part_id=0.5,
            droop=0.04,
            sun_bias=0.34,
            seed=seed * 100 + idx,
        )
        if pos[2] >= 0.42:
            blossom_sites.append((pos, h_w))

    # Stud upper/outer sunlit dome with cupped 5-petal coral-rose blossoms (part_id = 1.0)
    rng_bl = np.random.default_rng(seed + 900)
    for idx_b, (b_pos, wind_w) in enumerate(blossom_sites):
        n_flowers = 2 if idx_b % 2 == 0 else 1
        for k in range(n_flowers):
            if builder.triangle_count + 20 > 5300:
                break
            out_dir = _unit(b_pos - canopy_center + np.array([0.0, 0.0, 0.45]))
            jitter_off = rng_bl.uniform(-0.14, 0.14, size=3)
            jitter_off[2] = abs(jitter_off[2]) * 0.9 + 0.06
            f_pos = b_pos + out_dir * 0.14 + jitter_off
            if f_pos[2] < 0.36:
                continue
            f_norm = _unit(out_dir + np.array([0.0, 0.0, 0.55]) + rng_bl.uniform(-0.22, 0.22, size=3))
            builder.add_blossom_rosette(
                center=f_pos,
                normal_dir=f_norm,
                radius=float(rng_bl.uniform(0.062, 0.086)),
                petal_count=5,
                cup_angle_deg=34.0,
                wind_weight=min(1.0, wind_w + 0.05),
                part_id=1.0,
                seed=seed * 500 + idx_b * 10 + k,
            )

    builder.project_foliage_normals(
        mode="lobe",
        blend=0.88,
        up_bias=0.36,
        lobe_centers=lobe_centers,
        lobe_weight=0.45,
    )
    return builder.export_glb(output_path, ao_strength=0.82)


def build_autumn_burning_bush(
    output_path: str | Path = "output/AutumnBurningBush/AutumnBurningBush.glb",
    seed: int = 502,
) -> Path:
    """Airy upright vase-shaped burning bush with dark stems and fiery crimson-to-gold autumn foliage."""
    rng = np.random.default_rng(seed)
    aerial = BranchSkeleton()

    n0 = aerial.add_node((0.0, 0.0, -0.11), parent=None, radius=0.088, is_root=True)
    n1 = aerial.add_node((0.0, 0.0, 0.19), parent=n0, radius=0.072, is_root=False)

    stem_count = 6
    mid_twigs: List[Tuple[np.ndarray, np.ndarray, float]] = []
    outer_flush_twigs: List[Tuple[np.ndarray, np.ndarray, float]] = []

    for i in range(stem_count):
        az = (2.0 * math.pi * i / stem_count) + rng.uniform(-0.16, 0.16)
        # Steep lower vase stem ascending before fanning outward
        el1 = math.radians(rng.uniform(58.0, 74.0))
        len1 = rng.uniform(0.55, 0.68)
        d1 = np.array([math.cos(el1) * math.cos(az), math.cos(el1) * math.sin(az), math.sin(el1)])
        p1 = aerial.nodes[n1].pos + d1 * len1
        s1 = aerial.add_node(p1, parent=n1, radius=0.036)

        # Mid-vase flare fork
        for side_s in (-1.0, 1.0):
            az_m = az + side_s * rng.uniform(0.32, 0.46)
            el_m = math.radians(rng.uniform(40.0, 56.0))
            len_m = rng.uniform(0.45, 0.58)
            d_m = np.array([math.cos(el_m) * math.cos(az_m), math.cos(el_m) * math.sin(az_m), math.sin(el_m)])
            pm = p1 + d_m * len_m
            sm = aerial.add_node(pm, parent=s1, radius=0.022)
            mid_twigs.append((pm, d_m, 0.55))

            # Layered horizontal-fanning upper twigs
            for f_k in (-1.0, 1.0):
                az_u = az_m + f_k * rng.uniform(0.28, 0.44)
                el_u = math.radians(rng.uniform(18.0, 42.0))
                len_u = rng.uniform(0.36, 0.48)
                d_u = np.array([math.cos(el_u) * math.cos(az_u), math.cos(el_u) * math.sin(az_u), math.sin(el_u)])
                pu = pm + d_u * len_u
                su = aerial.add_node(pu, parent=sm, radius=0.011)
                aerial.nodes[su].is_tip = True
                if pu[2] >= 1.28 or f_k > 0:
                    outer_flush_twigs.append((pu, d_u, 0.88))
                else:
                    mid_twigs.append((pu, d_u, 0.72))

        # Upright upper leader shoot from s1
        el_top = math.radians(rng.uniform(62.0, 78.0))
        az_top = az + rng.uniform(-0.22, 0.22)
        d_top = np.array([math.cos(el_top) * math.cos(az_top), math.cos(el_top) * math.sin(az_top), math.sin(el_top)])
        p_top = p1 + d_top * rng.uniform(0.48, 0.62)
        s_top = aerial.add_node(p_top, parent=s1, radius=0.012)
        aerial.nodes[s_top].is_tip = True
        outer_flush_twigs.append((p_top, d_top, 0.96))

        # Every second stem adds an inner-vase crown shoot so the upper canopy forms a full fountain
        if i % 2 == 0:
            az_in = az + rng.uniform(-0.35, 0.35)
            el_in = math.radians(rng.uniform(68.0, 82.0))
            d_in = np.array([math.cos(el_in) * math.cos(az_in), math.cos(el_in) * math.sin(az_in), math.sin(el_in)])
            p_in1 = p1 + d_in * rng.uniform(0.40, 0.52)
            s_in1 = aerial.add_node(p_in1, parent=s1, radius=0.018)
            mid_twigs.append((p_in1, d_in, 0.68))

            d_in2 = _unit(d_in + np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), 0.35]))
            p_in2 = p_in1 + d_in2 * rng.uniform(0.32, 0.42)
            s_in2 = aerial.add_node(p_in2, parent=s_in1, radius=0.011)
            aerial.nodes[s_in2].is_tip = True
            outer_flush_twigs.append((p_in2, d_in2, 0.95))

    aerial.finalize_topology(tip_radius=0.012, pipe_exponent=2.2, root_flare_scale=1.35, root_flare_height=0.38)
    aerial.nodes[n0].radius = max(0.10, aerial.nodes[n1].radius * 1.25)

    root_angles = [(2.0 * math.pi * k / 5.0) + float(rng.uniform(-0.20, 0.20)) for k in range(5)]
    roots = _build_shrub_roots(root_angles, collar_radius=float(aerial.nodes[n0].radius), spread_scale=0.90, seed=seed + 22)

    builder = FloraMeshBuilder()
    builder.set_palette(
        bark=(86, 72, 68),
        foliage=(148, 38, 44),
        foliage_tip=(222, 84, 42),
        bloom=(246, 186, 56),
    )

    builder.add_welded_skeleton_branches(
        aerial, min_radial_segments=4, max_radial_segments=7, subdivisions_per_segment=1,
        part_id=0.0, pin_z_height=0.18, flute_angles=root_angles, flute_strength=0.26, flute_height=0.35, bark_roughness=0.025, seed=seed,
    )
    builder.add_welded_skeleton_branches(
        roots, min_radial_segments=4, max_radial_segments=5, subdivisions_per_segment=1,
        part_id=0.0, pin_z_height=0.18, bark_roughness=0.02, seed=seed + 1,
    )

    canopy_center = np.array([0.0, 0.0, 1.05], dtype=np.float64)

    # 1. Sunlit outer golden-amber autumn tip flushes (part_id = 1.0)
    for idx, (pos, t_dir, w_val) in enumerate(outer_flush_twigs):
        if builder.triangle_count > 3100:
            break
        builder.add_leaf_spray(
            origin=pos,
            twig_dir=t_dir,
            canopy_center=canopy_center,
            leaf_count=int(rng.integers(12, 15)),
            spray_radius=float(rng.uniform(0.24, 0.32)),
            leaf_length=float(rng.uniform(0.18, 0.23)),
            leaf_width=float(rng.uniform(0.090, 0.115)),
            wind_weight=w_val,
            part_id=1.0,
            droop=0.04,
            sun_bias=0.36,
            seed=seed * 300 + idx,
        )

    # 2. Inner/mid deep crimson-to-scarlet deciduous sprays (part_id = 0.5)
    for idx, (pos, t_dir, w_val) in enumerate(mid_twigs):
        if builder.triangle_count + 64 > 5300:
            break
        builder.add_leaf_spray(
            origin=pos,
            twig_dir=t_dir,
            canopy_center=canopy_center,
            leaf_count=int(rng.integers(16, 20)),
            spray_radius=float(rng.uniform(0.26, 0.34)),
            leaf_length=float(rng.uniform(0.20, 0.25)),
            leaf_width=float(rng.uniform(0.095, 0.122)),
            wind_weight=w_val,
            part_id=0.5,
            droop=0.05,
            sun_bias=0.28,
            seed=seed * 700 + idx,
        )

    builder.project_foliage_normals(mode="ellipsoid", blend=0.88, up_bias=0.34)
    return builder.export_glb(output_path, ao_strength=0.84)


def build_alpine_juniper_bush(
    output_path: str | Path = "output/AlpineJuniperBush/AlpineJuniperBush.glb",
    seed: int = 603,
) -> Path:
    """Low sprawling windswept alpine juniper with blue-teal conifer plumes and powdery juniper berries."""
    rng = np.random.default_rng(seed)
    aerial = BranchSkeleton()

    n0 = aerial.add_node((0.0, 0.0, -0.11), parent=None, radius=0.092, is_root=True)
    n1 = aerial.add_node((0.0, 0.0, 0.20), parent=n0, radius=0.076, is_root=False)

    bough_count = 7
    bough_segments: List[Tuple[np.ndarray, np.ndarray, float, float, bool]] = []
    berry_sites: List[Tuple[np.ndarray, float]] = []

    for i in range(bough_count):
        az = (2.0 * math.pi * i / bough_count) + rng.uniform(-0.14, 0.14)
        # Low sprawling first segment creeping outward while keeping sprays clear of Z=0
        el1 = math.radians(rng.uniform(16.0, 28.0))
        len1 = rng.uniform(0.42, 0.54)
        d1 = np.array([math.cos(el1) * math.cos(az), math.cos(el1) * math.sin(az), math.sin(el1)])
        p1 = aerial.nodes[n1].pos + d1 * len1
        p1[2] = max(0.32, p1[2])
        s1 = aerial.add_node(p1, parent=n1, radius=0.042)
        inner_start = 0.55 * aerial.nodes[n1].pos + 0.45 * p1
        inner_start[2] = max(0.26, inner_start[2])
        bough_segments.append((inner_start, p1.copy(), 0.25, 0.48, False))

        # Arching outer ascending tip
        az2 = az + rng.uniform(-0.20, 0.20)
        el2 = math.radians(rng.uniform(22.0, 42.0))
        len2 = rng.uniform(0.40, 0.52)
        d2 = np.array([math.cos(el2) * math.cos(az2), math.cos(el2) * math.sin(az2), math.sin(el2)])
        p2 = p1 + d2 * len2
        p2[2] = max(0.38, p2[2])
        s2 = aerial.add_node(p2, parent=s1, radius=0.018)
        aerial.nodes[s2].is_tip = True
        bough_segments.append((p1.copy(), p2.copy(), 0.48, 0.86, True))
        berry_sites.append((0.5 * (p1 + p2), 0.72))

        # 2 lateral spreading conifer boughlets per main arm
        for side_s in (-1.0, 1.0):
            az_l = az + side_s * rng.uniform(0.42, 0.62)
            el_l = math.radians(rng.uniform(18.0, 34.0))
            len_l = rng.uniform(0.36, 0.46)
            d_l = np.array([math.cos(el_l) * math.cos(az_l), math.cos(el_l) * math.sin(az_l), math.sin(el_l)])
            pl = p1 + d_l * len_l
            pl[2] = max(0.34, pl[2])
            sl = aerial.add_node(pl, parent=s1, radius=0.015)
            aerial.nodes[sl].is_tip = True
            bough_segments.append((p1.copy(), pl.copy(), 0.45, 0.82, True))
            berry_sites.append((0.65 * pl + 0.35 * p1, 0.68))

    # Central upper windswept juniper mound crest (keeps X/Y centered & crown layered)
    for k_c in range(4):
        az_c = math.radians(k_c * 90.0 + 25.0 + rng.uniform(-12.0, 12.0))
        el_c = math.radians(rng.uniform(44.0, 62.0))
        len_c = rng.uniform(0.42, 0.54)
        d_c = np.array([math.cos(el_c) * math.cos(az_c), math.cos(el_c) * math.sin(az_c), math.sin(el_c)])
        pc = aerial.nodes[n1].pos + d_c * len_c
        sc = aerial.add_node(pc, parent=n1, radius=0.018)
        aerial.nodes[sc].is_tip = True
        crest_start = 0.65 * aerial.nodes[n1].pos + 0.35 * pc
        bough_segments.append((crest_start, pc.copy(), 0.40, 0.94, True))
        berry_sites.append((0.7 * pc + 0.3 * aerial.nodes[n1].pos, 0.85))

    aerial.finalize_topology(tip_radius=0.014, pipe_exponent=2.2, root_flare_scale=1.35, root_flare_height=0.32)
    aerial.nodes[n0].radius = max(0.11, aerial.nodes[n1].radius * 1.25)

    root_angles = [(2.0 * math.pi * k / 5.0) + float(rng.uniform(-0.20, 0.20)) for k in range(5)]
    roots = _build_shrub_roots(root_angles, collar_radius=float(aerial.nodes[n0].radius), spread_scale=1.05, seed=seed + 33)

    builder = FloraMeshBuilder()
    builder.set_palette(
        bark=(128, 78, 56),
        foliage=(56, 114, 110),
        foliage_tip=(122, 182, 166),
        bloom=(142, 178, 248),
    )

    builder.add_welded_skeleton_branches(
        aerial, min_radial_segments=4, max_radial_segments=7, subdivisions_per_segment=1,
        part_id=0.0, pin_z_height=0.16, flute_angles=root_angles, flute_strength=0.28, flute_height=0.30, bark_roughness=0.032, seed=seed,
    )
    builder.add_welded_skeleton_branches(
        roots, min_radial_segments=4, max_radial_segments=5, subdivisions_per_segment=1,
        part_id=0.0, pin_z_height=0.16, bark_roughness=0.025, seed=seed + 1,
    )

    canopy_center = np.array([0.0, 0.0, 0.36], dtype=np.float64)
    # Place conifer plumes along all terminal & upper segments first
    bough_segments.sort(key=lambda s: (0 if s[4] else 1, -s[1][2]))

    for idx, (p0, p1, w0, w1, is_term) in enumerate(bough_segments):
        if builder.triangle_count > 4600:
            break
        pairs = 6 if is_term else 4
        n_len = float(rng.uniform(0.22, 0.28)) if is_term else float(rng.uniform(0.16, 0.21))
        builder.add_conifer_bough_spray(
            start_pos=p0,
            end_pos=p1,
            canopy_center=canopy_center,
            shoot_pairs=pairs,
            needle_length=n_len,
            needle_width=float(rng.uniform(0.088, 0.115)),
            spread_angle_deg=48.0,
            drape_droop=0.028 if is_term else 0.018,
            wind_start=w0,
            wind_end=w1,
            part_id=0.5,
            add_terminal_tuft=is_term,
            seed=seed * 400 + idx,
        )

    # Nestle powdery periwinkle-blue juniper berry clusters onto sunlit upper shoots
    for idx_b, (b_pos, wind_w) in enumerate(berry_sites):
        if builder.triangle_count + 24 > 5300:
            break
        c_pos = b_pos + np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(0.03, 0.07)])
        if c_pos[2] < 0.24:
            continue
        builder.add_berry_cluster(
            center=c_pos,
            count=3,
            berry_radius=float(rng.uniform(0.024, 0.032)),
            spread=0.032,
            wind_weight=wind_w,
            part_id=1.0,
            seed=seed * 800 + idx_b,
        )

    builder.project_foliage_normals(mode="hemisphere", blend=0.88, up_bias=0.30)
    return builder.export_glb(output_path, ao_strength=0.82)


if __name__ == "__main__":
    for out_path in (
        build_azalea_blossom_bush(),
        build_autumn_burning_bush(),
        build_alpine_juniper_bush(),
    ):
        print(f"Generated {out_path} successfully.")
