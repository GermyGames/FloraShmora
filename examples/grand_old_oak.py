#!/usr/bin/env python3
"""
examples/grand_old_oak.py — Proper procedural centuries-old open-grown oak tree.

Generates a multi-order botanical skeleton (gnarled fluted trunk, 7 sinuous
forked buttress roots, 6 spreading scaffold boughs + central crown leader,
curved secondary limbs, and Runions space-colonized tertiary branches & twigs),
swept with continuous Catmull-Rom parallel-transport welded tubes, dressed with
~2,400+ individual 3D V-folded phyllotactic oak leaf blades, and shaded with
volumetric 3D sky-ray Ambient Occlusion.

Usage:
  python florashmora.py run examples/grand_old_oak.py --budget 16000
  python examples/grand_old_oak.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.flora_builder import BranchSkeleton, FloraMeshBuilder


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _rotate_axis(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = _unit(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return v * c + np.cross(ax, v) * s + ax * (float(np.dot(ax, v)) * (1.0 - c))


def _build_forked_buttress_roots(
    root_angles: Sequence[float],
    seed: int = 42,
) -> BranchSkeleton:
    """Create 7 sinuous curved buttress roots (with secondary forked toes) pinned at wind_r=0."""
    rng = np.random.default_rng(seed + 77)
    root_skel = BranchSkeleton()

    for idx, base_az in enumerate(root_angles):
        flare_r = rng.uniform(0.44, 0.52)
        flare_z = rng.uniform(0.01, 0.05)

        arch_r = rng.uniform(1.05, 1.28)
        arch_z = rng.uniform(0.00, 0.03)
        arch_az = base_az + rng.uniform(-0.14, 0.14)

        snake_r = rng.uniform(1.85, 2.18)
        snake_z = rng.uniform(-0.04, -0.01)
        snake_az = arch_az + rng.uniform(-0.20, 0.20)

        tip_r = rng.uniform(2.48, 2.86)
        tip_z = rng.uniform(-0.16, -0.13)
        tip_az = snake_az + rng.uniform(-0.16, 0.16)

        p0 = (flare_r * math.cos(base_az), flare_r * math.sin(base_az), flare_z)
        p1 = (arch_r * math.cos(arch_az), arch_r * math.sin(arch_az), arch_z)
        p2 = (snake_r * math.cos(snake_az), snake_r * math.sin(snake_az), snake_z)
        p3 = (tip_r * math.cos(tip_az), tip_r * math.sin(tip_az), tip_z)

        r0 = rng.uniform(0.23, 0.27)
        r1 = rng.uniform(0.14, 0.17)
        r2 = rng.uniform(0.075, 0.095)
        r3 = rng.uniform(0.028, 0.035)

        n0 = root_skel.add_node(p0, parent=None, radius=r0, is_root=True)
        n1 = root_skel.add_node(p1, parent=n0, radius=r1, is_root=True)
        n2 = root_skel.add_node(p2, parent=n1, radius=r2, is_root=True)
        n3 = root_skel.add_node(p3, parent=n2, radius=r3, is_root=True)
        root_skel.nodes[n3].is_tip = True

        if idx % 7 in (0, 1, 3, 4, 6):
            side_sign = 1.0 if (idx % 2 == 0) else -1.0
            f_az1 = arch_az + side_sign * rng.uniform(0.26, 0.40)
            f_r1 = arch_r + rng.uniform(0.60, 0.85)
            f_z1 = rng.uniform(-0.04, -0.01)

            f_az2 = f_az1 + side_sign * rng.uniform(0.08, 0.18)
            f_r2 = f_r1 + rng.uniform(0.55, 0.78)
            f_z2 = rng.uniform(-0.15, -0.12)

            pf1 = (f_r1 * math.cos(f_az1), f_r1 * math.sin(f_az1), f_z1)
            pf2 = (f_r2 * math.cos(f_az2), f_r2 * math.sin(f_az2), f_z2)

            fn1 = root_skel.add_node(pf1, parent=n1, radius=r1 * 0.56, is_root=True)
            fn2 = root_skel.add_node(pf2, parent=fn1, radius=r3 * 0.88, is_root=True)
            root_skel.nodes[fn2].is_tip = True

    return root_skel


def _sample_multilobe_oak_attractors(
    lobe_centers: Sequence[np.ndarray],
    rng: np.random.Generator,
    total_count: int = 760,
) -> np.ndarray:
    """Generate a multi-lobed ancient oak attractor cloud (broad dome + sub-crowns + high crest)."""
    pts: List[np.ndarray] = []

    # 38% across a wide rounded umbrella dome
    dome_target = int(total_count * 0.38)
    dome_center = np.array([0.0, 0.0, 6.25], dtype=np.float64)
    dome_radii = np.array([5.55, 5.40, 2.45], dtype=np.float64)
    while len(pts) < dome_target:
        cand = rng.uniform(-1.0, 1.0, size=(dome_target * 2, 3))
        inside = cand[np.sum(cand * cand, axis=1) <= 1.0]
        for p in inside:
            pt = dome_center + p * dome_radii
            if pt[2] >= 3.55:
                pts.append(pt)
                if len(pts) >= dome_target:
                    break

    # 62% across primary sub-crown lobes + lofty upper crest domes
    per_lobe = max(1, (total_count - len(pts)) // len(lobe_centers))
    for i, lc in enumerate(lobe_centers):
        is_crest = i >= len(lobe_centers) - 2
        lobe_rad = np.array([2.55, 2.55, 1.55], dtype=np.float64) if is_crest else np.array([2.15, 2.15, 1.45], dtype=np.float64)
        added = 0
        while added < per_lobe:
            cand = rng.uniform(-1.0, 1.0, size=(per_lobe * 2, 3))
            inside = cand[np.sum(cand * cand, axis=1) <= 1.0]
            for p in inside:
                pt = lc + p * lobe_rad
                if pt[2] >= 3.45:
                    pts.append(pt)
                    added += 1
                    if added >= per_lobe:
                        break

    return np.asarray(pts[:total_count], dtype=np.float64)


def _grow_crown_space_colonization(
    skel: BranchSkeleton,
    seed_min_idx: int,
    attractors: np.ndarray,
    step_length: float = 0.62,
    influence_radius: float = 2.45,
    kill_radius: float = 0.78,
    upward_bias: float = 0.18,
    max_iterations: int = 24,
    max_total_nodes: int = 195,
    tip_radius: float = 0.032,
) -> None:
    """Grow Order-3 branches and fine twigs into the multi-lobed attractor cloud."""
    active = np.ones(len(attractors), dtype=bool)

    for _ in range(max_iterations):
        if not np.any(active) or len(skel.nodes) >= max_total_nodes:
            break

        cand_indices = [
            n.idx
            for n in skel.nodes
            if not n.is_root and n.idx >= seed_min_idx and n.pos[2] >= 2.95
        ]
        if not cand_indices:
            break

        all_aerial = np.asarray([n.pos for n in skel.nodes if not n.is_root], dtype=np.float64)
        cand_pos = np.asarray([skel.nodes[i].pos for i in cand_indices], dtype=np.float64)

        active_idx = np.where(active)[0]
        active_pts = attractors[active_idx]

        diff = active_pts[:, None, :] - cand_pos[None, :, :]
        dists = np.linalg.norm(diff, axis=2)

        nearest_col = np.argmin(dists, axis=1)
        nearest_dist = dists[np.arange(len(active_idx)), nearest_col]

        killed = nearest_dist < kill_radius
        if np.any(killed):
            active[active_idx[killed]] = False

        influencing = (~killed) & (nearest_dist <= influence_radius)
        if not np.any(influencing):
            break

        pull_sums: Dict[int, np.ndarray] = {}
        for k in np.where(influencing)[0]:
            col = int(nearest_col[k])
            node_id = cand_indices[col]
            vec = diff[k, col] / max(1e-9, nearest_dist[k])
            if node_id not in pull_sums:
                pull_sums[node_id] = vec.copy()
            else:
                pull_sums[node_id] += vec

        grew_any = False
        ranked = sorted(
            pull_sums.items(),
            key=lambda kv: float(np.linalg.norm(kv[1])),
            reverse=True,
        )
        for node_id, vec_sum in ranked:
            if len(skel.nodes) >= max_total_nodes:
                break
            p_node = skel.nodes[node_id]
            parent_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if p_node.parent is not None:
                parent_dir = _unit(p_node.pos - skel.nodes[p_node.parent].pos)

            direction = _unit(vec_sum) + 0.22 * parent_dir + np.array([0.0, 0.0, upward_bias], dtype=np.float64)
            direction = _unit(direction)
            new_pos = p_node.pos + direction * step_length
            if new_pos[2] < 3.20:
                new_pos[2] = 3.20

            if float(np.min(np.linalg.norm(all_aerial - new_pos[None, :], axis=1))) > step_length * 0.56:
                skel.add_node(new_pos, parent=node_id, radius=tip_radius)
                all_aerial = np.vstack([all_aerial, new_pos[None, :]])
                grew_any = True

        if not grew_any:
            break


def build_grand_old_oak(
    output_path: str | Path = "output/GrandOldOak/GrandOldOak.glb",
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    aerial = BranchSkeleton()

    # Order 0: Gnarled fluted ancient trunk (embedded below Z=0 with is_root=True for pinning).
    n0 = aerial.add_node((0.00, 0.00, -0.14), parent=None, radius=0.90, is_root=True)
    n1 = aerial.add_node((0.03, -0.01, 0.42), parent=n0, radius=0.60, is_root=False)
    n2 = aerial.add_node((0.12, -0.08, 1.24), parent=n1, radius=0.54, is_root=False)
    n3 = aerial.add_node((-0.05, 0.10, 2.02), parent=n2, radius=0.50, is_root=False)
    n4 = aerial.add_node((0.02, -0.02, 2.68), parent=n3, radius=0.44, is_root=False)

    root_angles = [
        (2.0 * math.pi * i / 7.0) + float(rng.uniform(-0.18, 0.18))
        for i in range(7)
    ]

    # Order 1: 6 heavy spreading scaffold boughs + 1 central crown-dome leader bough.
    bough_specs = [
        # (parent_idx, az_deg, seg_elevs_deg, seg_lens, seg_twists_deg)
        (n3, 18.0, (24.0, 14.0, 32.0), (1.42, 1.28, 1.15), (0.0, -14.0, 12.0)),
        (n3, 142.0, (26.0, 16.0, 34.0), (1.38, 1.26, 1.12), (0.0, 15.0, -10.0)),
        (n4, 258.0, (22.0, 15.0, 30.0), (1.40, 1.25, 1.15), (0.0, -12.0, 14.0)),
        (n4, 82.0, (44.0, 36.0, 46.0), (1.28, 1.18, 1.08), (0.0, 12.0, -14.0)),
        (n4, 202.0, (42.0, 34.0, 44.0), (1.32, 1.18, 1.06), (0.0, -14.0, 10.0)),
        (n4, 320.0, (46.0, 38.0, 48.0), (1.26, 1.16, 1.06), (0.0, 10.0, -12.0)),
        # Central upper leader bough bridging the crown crest into a grand rounded oak dome
        (n4, 52.0, (74.0, 66.0, 74.0), (1.42, 1.32, 1.16), (0.0, 145.0, 125.0)),
    ]

    primary_joints: List[Tuple[int, np.ndarray, bool]] = []
    lobe_centers: List[np.ndarray] = []

    for b_idx, (parent_idx, az_deg, elevs, lens, twists) in enumerate(bough_specs):
        cur_idx = parent_idx
        cur_az = az_deg
        is_leader = (b_idx == len(bough_specs) - 1)
        bough_nodes: List[int] = []
        for seg_i in range(3):
            cur_az += twists[seg_i]
            az_r = math.radians(cur_az)
            el_r = math.radians(elevs[seg_i])
            d = np.array([
                math.cos(el_r) * math.cos(az_r),
                math.cos(el_r) * math.sin(az_r),
                math.sin(el_r),
            ], dtype=np.float64)
            pos = aerial.nodes[cur_idx].pos + d * lens[seg_i]
            cur_idx = aerial.add_node(pos, parent=cur_idx, radius=0.14)
            bough_nodes.append(cur_idx)
            if seg_i >= 1:
                primary_joints.append((cur_idx, d, is_leader))

        tip_pos = aerial.nodes[bough_nodes[-1]].pos
        lobe_centers.append(tip_pos + np.array([0.0, 0.0, 1.25], dtype=np.float64))

    # Add two lofty central crest attractor lobes so the upper dome arches proudly overhead.
    lobe_centers.append(np.array([0.0, 0.0, 7.60], dtype=np.float64))
    lobe_centers.append(np.array([0.35, -0.30, 7.25], dtype=np.float64))

    seed_min_idx = len(aerial.nodes)

    # Order 2: Secondary limbs fanning outward/laterally from primary boughs (and radially on leader).
    for joint_node_id, limb_dir, is_leader in primary_joints:
        p_pos = aerial.nodes[joint_node_id].pos
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        if is_leader:
            # Fan 3 radiating upper-dome limbs around the central leader
            for k_ang in (40.0, 165.0, 285.0):
                az_r = math.radians(k_ang + rng.uniform(-16.0, 16.0))
                el_r = math.radians(rng.uniform(28.0, 44.0))
                cur_dir = np.array([
                    math.cos(el_r) * math.cos(az_r),
                    math.cos(el_r) * math.sin(az_r),
                    math.sin(el_r),
                ], dtype=np.float64)
                cur_p_idx = joint_node_id
                for seg_len in (0.78, 0.68):
                    cur_dir = _unit(cur_dir + 0.16 * world_up + rng.uniform(-0.10, 0.10, size=3))
                    nxt_pos = aerial.nodes[cur_p_idx].pos + cur_dir * seg_len
                    cur_p_idx = aerial.add_node(nxt_pos, parent=cur_p_idx, radius=0.07)
            continue

        radial_xy = _unit(np.array([p_pos[0], p_pos[1], 0.0], dtype=np.float64))
        side_xy = np.array([-radial_xy[1], radial_xy[0], 0.0], dtype=np.float64)

        for branch_sign in (-1.0, 1.0):
            lat_angle = branch_sign * math.radians(rng.uniform(34.0, 50.0))
            d0 = _rotate_axis(limb_dir, world_up, lat_angle)
            d0 = _unit(d0 + 0.25 * radial_xy + rng.uniform(0.16, 0.34) * world_up)

            cur_p_idx = joint_node_id
            cur_dir = d0
            seg_lens = (rng.uniform(0.74, 0.90), rng.uniform(0.62, 0.78))
            for k, slen in enumerate(seg_lens):
                if k > 0:
                    cur_dir = _unit(
                        cur_dir
                        + branch_sign * 0.16 * side_xy
                        + 0.22 * world_up
                        + rng.uniform(-0.10, 0.10, size=3)
                    )
                nxt_pos = aerial.nodes[cur_p_idx].pos + cur_dir * slen
                if nxt_pos[2] < 3.15:
                    nxt_pos[2] = 3.15
                cur_p_idx = aerial.add_node(nxt_pos, parent=cur_p_idx, radius=0.07)

    # Order 3: Runions space colonization for tertiary branches & fine twigs inside multi-lobed crown.
    attractors = _sample_multilobe_oak_attractors(lobe_centers, rng=rng, total_count=760)
    _grow_crown_space_colonization(
        skel=aerial,
        seed_min_idx=seed_min_idx,
        attractors=attractors,
        step_length=0.62,
        influence_radius=2.45,
        kill_radius=0.78,
        upward_bias=0.18,
        max_iterations=24,
        max_total_nodes=212,
        tip_radius=0.032,
    )

    aerial.finalize_topology(
        tip_radius=0.032,
        pipe_exponent=2.35,
        root_flare_scale=1.62,
        root_flare_height=1.65,
    )

    aerial.nodes[n0].radius = max(0.90, aerial.nodes[n1].radius * 1.40)
    aerial.nodes[n1].radius = max(0.60, aerial.nodes[n1].radius)
    aerial.nodes[n2].radius = max(0.52, aerial.nodes[n2].radius)
    aerial.nodes[n3].radius = max(0.45, aerial.nodes[n3].radius)
    aerial.nodes[n4].radius = max(0.39, aerial.nodes[n4].radius)

    builder = FloraMeshBuilder()

    builder.add_welded_skeleton_branches(
        aerial,
        min_radial_segments=4,
        max_radial_segments=12,
        subdivisions_per_segment=2,
        part_id=0.0,
        pin_z_height=0.25,
        flute_angles=root_angles,
        flute_strength=0.38,
        flute_height=1.75,
        bark_roughness=0.035,
        seed=seed,
    )

    roots = _build_forked_buttress_roots(root_angles=root_angles, seed=seed)
    builder.add_welded_skeleton_branches(
        roots,
        min_radial_segments=4,
        max_radial_segments=6,
        subdivisions_per_segment=2,
        part_id=0.0,
        pin_z_height=0.25,
        bark_roughness=0.03,
        seed=seed + 19,
    )

    # Populate twig-anchored 3D V-folded oak leaf sprays across ALL tips first, then sub-twigs.
    max_path = max(1e-6, max(n.path_dist for n in aerial.nodes))
    canopy_center = np.array([0.0, 0.0, 5.95], dtype=np.float64)

    tip_nodes = [
        n for n in aerial.nodes if not n.is_root and n.is_tip and n.pos[2] >= 3.20
    ]
    # Cover upper/outer tips first so the crown dome & silhouette are always richly dressed.
    tip_nodes.sort(key=lambda n: (n.pos[2], n.path_dist), reverse=True)

    sub_twig_nodes = [
        n
        for n in aerial.nodes
        if not n.is_root and not n.is_tip and n.radius <= 0.115 and n.pos[2] >= 3.55
    ]
    sub_twig_nodes.sort(key=lambda n: (n.pos[2], n.path_dist), reverse=True)

    def _twig_wind_weight(node) -> float:
        base_w = (node.path_dist / max_path) ** 1.35
        height_w = np.clip((node.pos[2] - 2.2) / 6.5, 0.0, 1.0)
        return float(np.clip(0.55 * base_w + 0.45 * height_w, 0.42, 0.96))

    spray_centers: List[np.ndarray] = []
    max_tris_budget = 14200

    # 1. Cover terminal twigs across the full crown dome.
    for idx, node in enumerate(tip_nodes):
        if builder.triangle_count + 56 > max_tris_budget:
            break
        p_pos = aerial.nodes[node.parent].pos if node.parent is not None else np.zeros(3)
        twig_dir = _unit(node.pos - p_pos)
        height_t = float(np.clip((node.pos[2] - 3.5) / 5.0, 0.0, 1.0))

        leaf_cnt = int(rng.integers(14, 18))
        builder.add_oak_leaf_spray(
            origin=node.pos,
            twig_dir=twig_dir,
            canopy_center=canopy_center,
            leaf_count=leaf_cnt,
            spray_radius=float(rng.uniform(0.54, 0.72)),
            leaf_length=float(rng.uniform(0.46, 0.58)),
            leaf_width=float(rng.uniform(0.28, 0.36)),
            wind_weight=_twig_wind_weight(node),
            part_id=0.5,
            droop=float(rng.uniform(0.08, 0.14)),
            sun_bias=0.20 + 0.32 * height_t,
            seed=seed * 1000 + idx,
        )
        spray_centers.append(node.pos)

    # 2. Layer complementary foliage sprays along outer sub-terminal twig nodes.
    for idx, node in enumerate(sub_twig_nodes):
        if builder.triangle_count + 48 > max_tris_budget:
            break
        if spray_centers:
            min_d = float(np.min(np.linalg.norm(np.asarray(spray_centers) - node.pos[None, :], axis=1)))
            if min_d < 0.28:
                continue

        p_pos = aerial.nodes[node.parent].pos if node.parent is not None else np.zeros(3)
        twig_dir = _unit(node.pos - p_pos)
        height_t = float(np.clip((node.pos[2] - 3.5) / 5.0, 0.0, 1.0))

        leaf_cnt = int(rng.integers(11, 15))
        builder.add_oak_leaf_spray(
            origin=node.pos,
            twig_dir=twig_dir,
            canopy_center=canopy_center,
            leaf_count=leaf_cnt,
            spray_radius=float(rng.uniform(0.46, 0.62)),
            leaf_length=float(rng.uniform(0.43, 0.54)),
            leaf_width=float(rng.uniform(0.26, 0.34)),
            wind_weight=_twig_wind_weight(node),
            part_id=0.5,
            droop=float(rng.uniform(0.09, 0.15)),
            sun_bias=0.18 + 0.28 * height_t,
            seed=seed * 2000 + idx,
        )
        spray_centers.append(node.pos)

    builder.project_foliage_normals(
        mode="lobe",
        blend=0.92,
        up_bias=0.28,
        lobe_centers=lobe_centers,
        lobe_weight=0.42,
    )

    return builder.export_glb(output_path, ao_strength=0.86)


if __name__ == "__main__":
    out = build_grand_old_oak()
    print(f"Generated {out} successfully.")
