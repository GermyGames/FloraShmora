#!/usr/bin/env python3
"""
examples/spruce_forest_set.py — Procedural set of 3 distinct spruce trees
(`YoungSpruce`, `NorwaySpruce`, `OldGrowthSpruce`) built with FloraShmora.

Each tree uses a continuous excurrent trunk with synced lower buttress roots,
golden-angle tiered whorls of J-curved sweeping boughs and lateral branchlets,
herringbone 3D V-folded conifer needle plumes (`add_conifer_bough_spray`),
tall-tree ground wind pinning (`pin_z_height`), and volumetric 3D sky-ray AO.

Usage:
  python florashmora.py run examples/spruce_forest_set.py --budget 16000
  python examples/spruce_forest_set.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.flora_builder import BranchSkeleton, FloraMeshBuilder, GOLDEN_ANGLE_RAD


@dataclass
class _BoughSprayTask:
    start_pos: np.ndarray
    end_pos: np.ndarray
    is_terminal: bool
    is_lateral: bool
    h_frac: float
    wind_start: float
    wind_end: float
    shoot_pairs: int
    needle_length: float
    needle_width: float
    spread_deg: float
    drape_droop: float
    add_tuft: bool


def _build_spruce_roots(
    root_angles: Sequence[float],
    trunk_base_radius: float,
    forked: bool,
    seed: int,
) -> BranchSkeleton:
    """Create shallow creeping buttress roots rooted smoothly inside the trunk base."""
    rng = np.random.default_rng(seed + 71)
    root_skel = BranchSkeleton()

    for idx, base_az in enumerate(root_angles):
        flare_r = trunk_base_radius * rng.uniform(0.46, 0.58)
        flare_z = rng.uniform(0.01, 0.04)

        arch_r = flare_r + trunk_base_radius * rng.uniform(1.35, 1.75)
        arch_z = rng.uniform(0.00, 0.025)
        arch_az = base_az + rng.uniform(-0.14, 0.14)

        snake_r = arch_r + trunk_base_radius * rng.uniform(1.65, 2.25)
        snake_z = rng.uniform(-0.04, -0.01)
        snake_az = arch_az + rng.uniform(-0.18, 0.18)

        tip_r = snake_r + trunk_base_radius * rng.uniform(1.40, 1.85)
        tip_z = rng.uniform(-0.16, -0.12)
        tip_az = snake_az + rng.uniform(-0.14, 0.14)

        p0 = (flare_r * math.cos(base_az), flare_r * math.sin(base_az), flare_z)
        p1 = (arch_r * math.cos(arch_az), arch_r * math.sin(arch_az), arch_z)
        p2 = (snake_r * math.cos(snake_az), snake_r * math.sin(snake_az), snake_z)
        p3 = (tip_r * math.cos(tip_az), tip_r * math.sin(tip_az), tip_z)

        r0 = trunk_base_radius * rng.uniform(0.38, 0.46)
        r1 = trunk_base_radius * rng.uniform(0.22, 0.28)
        r2 = trunk_base_radius * rng.uniform(0.11, 0.15)
        r3 = max(0.018, trunk_base_radius * rng.uniform(0.055, 0.075))

        n0 = root_skel.add_node(p0, parent=None, radius=r0, is_root=True)
        n1 = root_skel.add_node(p1, parent=n0, radius=r1, is_root=True)
        n2 = root_skel.add_node(p2, parent=n1, radius=r2, is_root=True)
        n3 = root_skel.add_node(p3, parent=n2, radius=r3, is_root=True)
        root_skel.nodes[n3].is_tip = True

        if forked and idx % 2 == 0:
            side_sign = 1.0 if ((idx // 2) % 2 == 0) else -1.0
            f_az1 = arch_az + side_sign * rng.uniform(0.26, 0.40)
            f_r1 = arch_r + trunk_base_radius * rng.uniform(1.15, 1.55)
            f_z1 = rng.uniform(-0.04, -0.01)

            f_az2 = f_az1 + side_sign * rng.uniform(0.08, 0.18)
            f_r2 = f_r1 + trunk_base_radius * rng.uniform(1.05, 1.45)
            f_z2 = rng.uniform(-0.15, -0.11)

            pf1 = (f_r1 * math.cos(f_az1), f_r1 * math.sin(f_az1), f_z1)
            pf2 = (f_r2 * math.cos(f_az2), f_r2 * math.sin(f_az2), f_z2)

            fn1 = root_skel.add_node(pf1, parent=n1, radius=r1 * 0.58, is_root=True)
            fn2 = root_skel.add_node(pf2, parent=fn1, radius=r3 * 0.90, is_root=True)
            root_skel.nodes[fn2].is_tip = True

    return root_skel


def build_spruce_tree(
    output_path: str | Path,
    height: float,
    crown_radius: float,
    trunk_base_radius: float,
    whorl_count: int,
    skirt_start_frac: float,
    envelope_exp: float = 0.85,
    boughs_per_whorl_base: int = 5,
    droop_base_deg: float = -16.0,
    hook_tip_deg: float = 16.0,
    drape_droop: float = 0.16,
    needle_length: float = 0.50,
    needle_width: float = 0.17,
    trunk_sway: float = 0.10,
    deadwood_count: int = 0,
    root_count: int = 6,
    forked_roots: bool = True,
    irregularity: float = 0.12,
    max_tris_budget: int = 14100,
    ao_strength: float = 0.86,
    seed: int = 101,
) -> Path:
    """Build a complete procedural spruce tree and export to binary .glb."""
    rng = np.random.default_rng(seed)
    aerial = BranchSkeleton()

    # Order 0: Smooth continuous excurrent central trunk (18 segments for natural organic curve).
    trunk_segs = 18
    trunk_nodes: List[int] = []
    sway_phase = rng.uniform(0.0, 2.0 * math.pi)

    n0 = aerial.add_node((0.0, 0.0, -0.14), parent=None, radius=trunk_base_radius, is_root=True)
    trunk_nodes.append(n0)

    prev_idx = n0
    for s in range(1, trunk_segs + 1):
        h_frac = s / float(trunk_segs)
        z = h_frac * height
        sway_env = math.sin(math.pi * (h_frac ** 0.85)) * trunk_sway
        sx = sway_env * math.cos(sway_phase + h_frac * 2.2)
        sy = sway_env * math.sin(sway_phase + h_frac * 2.2)

        taper_r = trunk_base_radius * (1.0 - 0.93 * (h_frac ** 0.78))
        if h_frac < 0.14:
            flare_t = 1.0 - (h_frac / 0.14)
            taper_r *= 1.0 + 0.30 * (flare_t * flare_t)
        rad = max(0.022, taper_r)

        prev_idx = aerial.add_node((sx, sy, z), parent=prev_idx, radius=rad, is_root=False)
        trunk_nodes.append(prev_idx)

    def _trunk_attach_at(h_frac: float) -> Tuple[int, np.ndarray]:
        f_idx = np.clip(h_frac * trunk_segs, 1.0, float(trunk_segs - 1))
        lo = int(math.floor(f_idx))
        hi = min(trunk_segs, lo + 1)
        alpha = f_idx - lo
        p_lo = aerial.nodes[trunk_nodes[lo]].pos
        p_hi = aerial.nodes[trunk_nodes[hi]].pos
        pos = (1.0 - alpha) * p_lo + alpha * p_hi
        attach_id = trunk_nodes[lo] if alpha < 0.5 else trunk_nodes[hi]
        return attach_id, pos

    # Short weathered lower deadwood stubs below the live foliage skirt.
    if deadwood_count > 0:
        dead_az0 = rng.uniform(0.0, 2.0 * math.pi)
        for d_i in range(deadwood_count):
            d_frac = rng.uniform(max(0.07, skirt_start_frac * 0.45), skirt_start_frac * 0.88)
            p_id, attach_p = _trunk_attach_at(d_frac)
            az = dead_az0 + d_i * (2.0 * math.pi / deadwood_count) + rng.uniform(-0.30, 0.30)
            stub_len = crown_radius * rng.uniform(0.20, 0.33)
            segs = 2
            cur_id = p_id
            cur_p = attach_p.copy()
            for k in range(segs):
                el = math.radians(rng.uniform(-32.0, -14.0) if k == 0 else rng.uniform(-20.0, 4.0))
                az_k = az + rng.uniform(-0.20, 0.20)
                d_vec = np.array([
                    math.cos(el) * math.cos(az_k),
                    math.cos(el) * math.sin(az_k),
                    math.sin(el),
                ], dtype=np.float64)
                cur_p = cur_p + d_vec * (stub_len / segs)
                r_stub = max(0.016, aerial.nodes[p_id].radius * (0.18 if k == 0 else 0.08))
                cur_id = aerial.add_node(cur_p, parent=cur_id, radius=r_stub, is_root=False)

    # Order 1 (Whorls of J-curved sweeping boughs) & Order 2 (lateral branchlets).
    spray_tasks: List[_BoughSprayTask] = []
    whorl_u = np.linspace(0.0, 1.0, whorl_count)
    whorl_fracs = skirt_start_frac + (0.945 - skirt_start_frac) * (whorl_u ** 0.90)

    for w_idx, h_frac in enumerate(whorl_fracs):
        c_t = float(np.clip((h_frac - skirt_start_frac) / max(1e-5, 1.0 - skirt_start_frac), 0.0, 1.0))
        attach_id, attach_pos = _trunk_attach_at(float(h_frac))
        parent_r = aerial.nodes[attach_id].radius

        skirt_flare = 0.88 + 0.16 * math.sin(math.pi * min(1.0, c_t * 2.4))
        bough_len_base = crown_radius * skirt_flare * ((1.0 - 0.90 * c_t) ** envelope_exp)
        bough_len_base = max(0.32, bough_len_base)

        if c_t > 0.82:
            n_boughs = 4
        elif c_t > 0.58:
            n_boughs = max(4, boughs_per_whorl_base - 1)
        else:
            n_boughs = boughs_per_whorl_base

        az_base = w_idx * GOLDEN_ANGLE_RAD + rng.uniform(-0.25, 0.25)

        for b_i in range(n_boughs):
            if irregularity > 0.18 and 0.10 < c_t < 0.72 and rng.random() < 0.07:
                continue

            az = az_base + (2.0 * math.pi * b_i / n_boughs) + rng.uniform(-0.18, 0.18)
            b_len = bough_len_base * rng.uniform(1.0 - irregularity, 1.0 + irregularity)

            if c_t < 0.55:
                n_segs = 3
                el0 = math.radians(droop_base_deg + 14.0 * c_t + rng.uniform(-5.0, 5.0))
                el1 = math.radians(droop_base_deg * 0.45 + 16.0 * c_t + rng.uniform(-5.0, 5.0))
                el2 = math.radians(hook_tip_deg + 14.0 * c_t + rng.uniform(-4.0, 6.0))
                elevs = [el0, el1, el2]
                seg_fracs = [0.36, 0.34, 0.30]
            else:
                n_segs = 2
                el0 = math.radians(4.0 + 34.0 * (c_t - 0.45) + rng.uniform(-4.0, 5.0))
                el1 = math.radians(hook_tip_deg + 28.0 * (c_t - 0.45) + rng.uniform(-3.0, 6.0))
                elevs = [el0, el1]
                seg_fracs = [0.52, 0.48]

            cur_id = attach_id
            cur_p = attach_pos.copy()
            cur_az = az
            bough_r0 = max(0.022, min(parent_r * 0.36, 0.032 + 0.038 * b_len))

            seg_records: List[Tuple[int, np.ndarray, np.ndarray, float]] = []
            for s_i in range(n_segs):
                cur_az += rng.uniform(-0.10, 0.10)
                el_s = elevs[s_i]
                d_s = np.array([
                    math.cos(el_s) * math.cos(cur_az),
                    math.cos(el_s) * math.sin(cur_az),
                    math.sin(el_s),
                ], dtype=np.float64)
                nxt_p = cur_p + d_s * (b_len * seg_fracs[s_i])
                seg_t = (s_i + 1) / float(n_segs)
                r_s = max(0.014, bough_r0 * (1.0 - 0.65 * seg_t))
                nxt_id = aerial.add_node(nxt_p, parent=cur_id, radius=r_s, is_root=False)
                seg_records.append((nxt_id, cur_p.copy(), nxt_p.copy(), cur_az))
                cur_id = nxt_id
                cur_p = nxt_p

            # Order-2 lateral branchlets along lower and mid boughs.
            if b_len >= 1.10 and len(seg_records) >= 2:
                lat_stations = [0, 1] if (b_len >= 1.95 and len(seg_records) == 3) else [0]
                for st_i in lat_stations:
                    parent_node_id, _, joint_pos, joint_az = seg_records[st_i]
                    lat_base_len = b_len * (0.44 if st_i == 0 else 0.34)
                    for side_sign in (-1.0, 1.0):
                        lat_az = joint_az + side_sign * math.radians(rng.uniform(36.0, 50.0))
                        lat_el = math.radians(rng.uniform(-14.0, 5.0) + 12.0 * c_t)
                        d_lat = np.array([
                            math.cos(lat_el) * math.cos(lat_az),
                            math.cos(lat_el) * math.sin(lat_az),
                            math.sin(lat_el),
                        ], dtype=np.float64)
                        lat_end = joint_pos + d_lat * (lat_base_len * rng.uniform(0.85, 1.12))
                        r_lat = max(0.012, aerial.nodes[parent_node_id].radius * 0.56)
                        aerial.add_node(lat_end, parent=parent_node_id, radius=r_lat, is_root=False)

                        w_st = float(np.clip(0.30 + 0.54 * c_t, 0.25, 0.94))
                        w_ed = float(np.clip(w_st + 0.14, 0.35, 0.99))
                        spray_tasks.append(
                            _BoughSprayTask(
                                start_pos=joint_pos,
                                end_pos=lat_end,
                                is_terminal=True,
                                is_lateral=True,
                                h_frac=float(h_frac),
                                wind_start=w_st,
                                wind_end=w_ed,
                                shoot_pairs=2,
                                needle_length=needle_length * (0.90 - 0.18 * c_t),
                                needle_width=needle_width * (0.96 - 0.14 * c_t),
                                spread_deg=44.0,
                                drape_droop=drape_droop * (0.95 - 0.30 * c_t),
                                add_tuft=True,
                            )
                        )

            for s_i, (_, s_p0, s_p1, _) in enumerate(seg_records):
                is_term = (s_i == len(seg_records) - 1)
                w_base = 0.20 + 0.58 * c_t
                w0 = float(np.clip(w_base + 0.16 * (s_i / float(len(seg_records))), 0.18, 0.94))
                w1 = float(np.clip(w_base + 0.22 * ((s_i + 1) / float(len(seg_records))), 0.25, 1.00))

                if is_term:
                    pairs = 3 if b_len > 1.25 else 2
                else:
                    pairs = 2 if (b_len > 1.45 and s_i == 1) else 1

                spray_tasks.append(
                    _BoughSprayTask(
                        start_pos=s_p0,
                        end_pos=s_p1,
                        is_terminal=is_term,
                        is_lateral=False,
                        h_frac=float(h_frac),
                        wind_start=w0,
                        wind_end=w1,
                        shoot_pairs=pairs,
                        needle_length=needle_length * (1.02 - 0.26 * c_t),
                        needle_width=needle_width * (1.02 - 0.16 * c_t),
                        spread_deg=42.0 if not is_term else 38.0,
                        drape_droop=drape_droop * (1.00 - 0.42 * c_t),
                        add_tuft=is_term,
                    )
                )

    children_map: List[List[int]] = [[] for _ in range(len(aerial.nodes))]
    for nd in aerial.nodes:
        if nd.parent is not None:
            children_map[nd.parent].append(nd.idx)
    for idx_n, nd in enumerate(aerial.nodes):
        nd.is_tip = (len(children_map[idx_n]) == 0) and (nd.parent is not None)

    root_angles = [
        (2.0 * math.pi * i / root_count) + float(rng.uniform(-0.18, 0.18))
        for i in range(root_count)
    ]

    builder = FloraMeshBuilder()
    pin_z_height = max(0.32, 0.045 * height)

    # subdivisions_per_segment=1 keeps boughs crisp and compact (~3,000-3,600 wood tris)
    # while the 18-segment trunk remains smooth, leaving budget to dress 100% of live whorls.
    builder.add_welded_skeleton_branches(
        aerial,
        min_radial_segments=4,
        max_radial_segments=10,
        subdivisions_per_segment=1,
        part_id=0.0,
        pin_z_height=pin_z_height,
        flute_angles=root_angles,
        flute_strength=0.36,
        flute_height=min(1.85, height * 0.16),
        bark_roughness=0.032,
        seed=seed,
    )

    roots = _build_spruce_roots(
        root_angles=root_angles,
        trunk_base_radius=trunk_base_radius,
        forked=forked_roots,
        seed=seed,
    )
    builder.add_welded_skeleton_branches(
        roots,
        min_radial_segments=4,
        max_radial_segments=6,
        subdivisions_per_segment=2,
        part_id=0.0,
        pin_z_height=pin_z_height,
        bark_roughness=0.025,
        seed=seed + 19,
    )

    canopy_center = np.array([0.0, 0.0, height * (0.48 + 0.35 * skirt_start_frac)], dtype=np.float64)

    # Apical leader spire needle plume at top of the trunk.
    apex_p1 = aerial.nodes[trunk_nodes[-1]].pos
    apex_p0 = apex_p1 - np.array([0.0, 0.0, min(0.55, height * 0.055)], dtype=np.float64)
    builder.add_conifer_bough_spray(
        start_pos=apex_p0,
        end_pos=apex_p1,
        canopy_center=canopy_center,
        shoot_pairs=3,
        needle_length=needle_length * 0.68,
        needle_width=needle_width * 0.78,
        spread_angle_deg=34.0,
        drape_droop=0.03,
        wind_start=0.92,
        wind_end=1.00,
        part_id=0.5,
        add_terminal_tuft=True,
        seed=seed * 5000,
    )

    # Sort top-down across terminal & upper whorls first, then inner boughs,
    # keeping ample margin so every live whorl receives lush conifer sprays.
    def _task_sort_key(t: _BoughSprayTask) -> Tuple[int, float]:
        if t.h_frac >= 0.72:
            tier = 0
        elif t.is_terminal:
            tier = 1
        else:
            tier = 2
        return (tier, -t.h_frac)

    spray_tasks.sort(key=_task_sort_key)

    for idx_t, task in enumerate(spray_tasks):
        est_tris = (task.shoot_pairs * 3 + (3 if task.add_tuft else 0)) * 4
        if builder.triangle_count + est_tris > max_tris_budget:
            continue
        builder.add_conifer_bough_spray(
            start_pos=task.start_pos,
            end_pos=task.end_pos,
            canopy_center=canopy_center,
            shoot_pairs=task.shoot_pairs,
            needle_length=task.needle_length,
            needle_width=task.needle_width,
            spread_angle_deg=task.spread_deg,
            drape_droop=task.drape_droop,
            wind_start=task.wind_start,
            wind_end=task.wind_end,
            part_id=0.5,
            add_terminal_tuft=task.add_tuft,
            seed=seed * 1000 + idx_t,
        )

    builder.project_foliage_normals(
        mode="cone",
        blend=0.90,
        up_bias=0.22,
    )

    return builder.export_glb(output_path, ao_strength=ao_strength)


def build_young_spruce(output_path: str | Path = "output/YoungSpruce/YoungSpruce.glb", seed: int = 101) -> Path:
    """Vigorous ~8.6 m young spruce with full low skirt and ascending spire boughs."""
    return build_spruce_tree(
        output_path=output_path,
        height=8.6,
        crown_radius=2.30,
        trunk_base_radius=0.25,
        whorl_count=12,
        skirt_start_frac=0.145,
        envelope_exp=0.88,
        boughs_per_whorl_base=5,
        droop_base_deg=-2.0,
        hook_tip_deg=22.0,
        drape_droop=0.11,
        needle_length=0.50,
        needle_width=0.175,
        trunk_sway=0.06,
        deadwood_count=0,
        root_count=5,
        forked_roots=False,
        irregularity=0.10,
        max_tris_budget=13800,
        ao_strength=0.86,
        seed=seed,
    )


def build_norway_spruce(output_path: str | Path = "output/NorwaySpruce/NorwaySpruce.glb", seed: int = 202) -> Path:
    """Classic ~13.6 m forest Norway spruce with sweeping J-curved drooping curtains."""
    return build_spruce_tree(
        output_path=output_path,
        height=13.6,
        crown_radius=3.20,
        trunk_base_radius=0.40,
        whorl_count=13,
        skirt_start_frac=0.145,
        envelope_exp=0.85,
        boughs_per_whorl_base=5,
        droop_base_deg=-15.0,
        hook_tip_deg=16.0,
        drape_droop=0.19,
        needle_length=0.56,
        needle_width=0.185,
        trunk_sway=0.11,
        deadwood_count=2,
        root_count=6,
        forked_roots=True,
        irregularity=0.12,
        max_tris_budget=14100,
        ao_strength=0.86,
        seed=seed,
    )


def build_old_growth_spruce(output_path: str | Path = "output/OldGrowthSpruce/OldGrowthSpruce.glb", seed: int = 303) -> Path:
    """Weathered ~15.6 m old-growth subalpine spruce with gnarled bole and snow-weighted tiers."""
    return build_spruce_tree(
        output_path=output_path,
        height=15.6,
        crown_radius=3.20,
        trunk_base_radius=0.49,
        whorl_count=13,
        skirt_start_frac=0.215,
        envelope_exp=0.80,
        boughs_per_whorl_base=5,
        droop_base_deg=-23.0,
        hook_tip_deg=11.0,
        drape_droop=0.23,
        needle_length=0.60,
        needle_width=0.195,
        trunk_sway=0.27,
        deadwood_count=4,
        root_count=6,
        forked_roots=True,
        irregularity=0.26,
        max_tris_budget=14150,
        ao_strength=0.88,
        seed=seed,
    )


if __name__ == "__main__":
    for path in (
        build_young_spruce(),
        build_norway_spruce(),
        build_old_growth_spruce(),
    ):
        print(f"Generated {path} successfully.")
