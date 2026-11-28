#!/usr/bin/env python3
"""
flora_builder.py — Deterministic procedural botanical mesh generator for FloraShmora.

Provides:
- SkeletonNode & BranchSkeleton: Hierarchical 3D branch/root graph with pipe-model radii
- generate_lsystem_skeleton(): 3D turtle L-system with tropism & stochastic/deterministic rules
- generate_space_colonization(): 3D Runions attractor-cloud tree & root-flare generator
- phyllotaxis_points(): Golden-angle (137.508°) spiral point & orientation generator
- FloraMeshBuilder: Low-poly swept branch tubes, stylized leaf clusters (bent spherical
  normals), tapered blades/petals, baked RGBA vertex colors (Wind/Flutter/ID/AO),
  and binary .glb / .ply export.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh


@dataclass
class SkeletonNode:
    idx: int
    pos: np.ndarray
    parent: Optional[int] = None
    radius: float = 0.05
    is_root: bool = False
    is_tip: bool = False
    path_dist: float = 0.0


@dataclass
class BranchSkeleton:
    nodes: List[SkeletonNode] = field(default_factory=list)

    def add_node(
        self,
        pos: Sequence[float],
        parent: Optional[int] = None,
        radius: float = 0.05,
        is_root: bool = False,
    ) -> int:
        p = np.asarray(pos, dtype=np.float64)
        p_dist = 0.0
        if parent is not None:
            p_dist = self.nodes[parent].path_dist + float(np.linalg.norm(p - self.nodes[parent].pos))
        idx = len(self.nodes)
        self.nodes.append(
            SkeletonNode(
                idx=idx,
                pos=p,
                parent=parent,
                radius=radius,
                is_root=is_root,
                path_dist=p_dist,
            )
        )
        return idx

    def finalize_topology(
        self,
        tip_radius: float = 0.015,
        pipe_exponent: float = 2.2,
        root_flare_scale: float = 1.45,
        root_flare_height: float = 0.45,
    ) -> None:
        n = len(self.nodes)
        if n == 0:
            return

        children: List[List[int]] = [[] for _ in range(n)]
        for node in self.nodes:
            if node.parent is not None:
                children[node.parent].append(node.idx)

        for i, node in enumerate(self.nodes):
            node.is_tip = (len(children[i]) == 0) and (node.parent is not None)

        order = sorted(range(n), key=lambda i: self.nodes[i].path_dist, reverse=True)
        for i in order:
            node = self.nodes[i]
            ch = children[i]
            if not ch:
                node.radius = max(node.radius, tip_radius)
            else:
                acc = sum(self.nodes[c].radius ** pipe_exponent for c in ch)
                computed = acc ** (1.0 / pipe_exponent)
                node.radius = max(node.radius, computed)

            if not node.is_root and 0.0 <= node.pos[2] < root_flare_height:
                t = 1.0 - (node.pos[2] / root_flare_height)
                node.radius *= 1.0 + (root_flare_scale - 1.0) * (t * t)


def _rotate_vec(v: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = axis / max(1e-9, np.linalg.norm(axis))
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return v * c + np.cross(ax, v) * s + ax * (np.dot(ax, v) * (1.0 - c))


def generate_lsystem_skeleton(
    axiom: str = "FFA",
    rules: Optional[Dict[str, str]] = None,
    iterations: int = 4,
    step_length: float = 0.42,
    step_decay: float = 0.84,
    angle_deg: float = 28.0,
    tropism_vec: Sequence[float] = (0.0, 0.0, 0.12),
    base_radius: float = 0.14,
    tip_radius: float = 0.018,
    seed: int = 7,
    jitter_deg: float = 4.0,
) -> BranchSkeleton:
    if rules is None:
        rules = {
            "A": "[&FL!A]/////[&FL!A]///////[&FL!A]",
            "F": "S/////F",
            "S": "FL",
            "L": "[+F][-F]",
        }

    seq = axiom
    for _ in range(iterations):
        seq = "".join(rules.get(ch, ch) for ch in seq)

    rng = np.random.default_rng(seed)
    skel = BranchSkeleton()
    root_idx = skel.add_node((0.0, 0.0, 0.0), parent=None, radius=base_radius)

    pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    heading = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    left = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    cur_parent = root_idx
    cur_step = step_length
    tropism = np.asarray(tropism_vec, dtype=np.float64)
    ang = math.radians(angle_deg)
    jit = math.radians(jitter_deg)

    stack: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]] = []

    for ch in seq:
        if ch in ("F", "G"):
            if jit > 0.0:
                heading = _rotate_vec(heading, up, rng.uniform(-jit, jit))
                heading = _rotate_vec(heading, left, rng.uniform(-jit, jit))
            heading = heading + tropism * 0.25
            heading /= max(1e-9, np.linalg.norm(heading))
            left = np.cross(up, heading)
            if np.linalg.norm(left) < 1e-6:
                left = np.array([1.0, 0.0, 0.0])
            left /= np.linalg.norm(left)
            up = np.cross(heading, left)

            pos = pos + heading * cur_step
            cur_parent = skel.add_node(pos, parent=cur_parent, radius=tip_radius)
            cur_step *= step_decay
        elif ch == "+":
            heading = _rotate_vec(heading, up, +ang)
            left = _rotate_vec(left, up, +ang)
        elif ch == "-":
            heading = _rotate_vec(heading, up, -ang)
            left = _rotate_vec(left, up, -ang)
        elif ch == "&":
            heading = _rotate_vec(heading, left, +ang)
            up = _rotate_vec(up, left, +ang)
        elif ch == "^":
            heading = _rotate_vec(heading, left, -ang)
            up = _rotate_vec(up, left, -ang)
        elif ch == "/":
            left = _rotate_vec(left, heading, +ang)
            up = _rotate_vec(up, heading, +ang)
        elif ch == "\\":
            left = _rotate_vec(left, heading, -ang)
            up = _rotate_vec(up, heading, -ang)
        elif ch == "!":
            cur_step *= 0.92
        elif ch == "[":
            stack.append((pos.copy(), heading.copy(), left.copy(), up.copy(), cur_parent, cur_step))
        elif ch == "]" and stack:
            pos, heading, left, up, cur_parent, cur_step = stack.pop()

    skel.finalize_topology(tip_radius=tip_radius)
    return skel


def generate_space_colonization(
    trunk_height: float = 1.6,
    crown_center: Sequence[float] = (0.0, 0.0, 2.7),
    crown_radii: Sequence[float] = (1.5, 1.5, 1.15),
    attractor_count: int = 240,
    step_length: float = 0.24,
    influence_radius: float = 1.15,
    kill_radius: float = 0.34,
    upward_bias: float = 0.18,
    max_iterations: int = 85,
    tip_radius: float = 0.022,
    add_roots: bool = True,
    root_count: int = 5,
    root_spread: float = 0.85,
    root_depth: float = 0.22,
    seed: int = 42,
) -> BranchSkeleton:
    rng = np.random.default_rng(seed)
    skel = BranchSkeleton()

    trunk_steps = max(2, int(round(trunk_height / step_length)))
    parent_idx: Optional[int] = None
    for s in range(trunk_steps + 1):
        z = (s / trunk_steps) * trunk_height
        wobble_x = rng.uniform(-0.03, 0.03) if s > 0 else 0.0
        wobble_y = rng.uniform(-0.03, 0.03) if s > 0 else 0.0
        parent_idx = skel.add_node((wobble_x, wobble_y, z), parent=parent_idx, radius=tip_radius)

    c_center = np.asarray(crown_center, dtype=np.float64)
    c_radii = np.asarray(crown_radii, dtype=np.float64)

    attractors: List[np.ndarray] = []
    while len(attractors) < attractor_count:
        cand = rng.uniform(-1.0, 1.0, size=(attractor_count * 2, 3))
        inside = cand[np.sum(cand * cand, axis=1) <= 1.0]
        for pt in inside:
            attractors.append(c_center + pt * c_radii)
            if len(attractors) >= attractor_count:
                break
    att_arr = np.asarray(attractors, dtype=np.float64)
    active = np.ones(len(att_arr), dtype=bool)

    for _ in range(max_iterations):
        if not np.any(active):
            break

        aerial_indices = [n.idx for n in skel.nodes if not n.is_root]
        node_positions = np.asarray([skel.nodes[i].pos for i in aerial_indices], dtype=np.float64)

        active_idx = np.where(active)[0]
        active_pts = att_arr[active_idx]

        diff = active_pts[:, None, :] - node_positions[None, :, :]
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
            node_id = aerial_indices[col]
            vec = diff[k, col] / max(1e-9, nearest_dist[k])
            if node_id not in pull_sums:
                pull_sums[node_id] = vec.copy()
            else:
                pull_sums[node_id] += vec

        grew_any = False
        for node_id, vec_sum in pull_sums.items():
            direction = vec_sum + np.array([0.0, 0.0, upward_bias])
            norm = float(np.linalg.norm(direction))
            if norm < 1e-6:
                continue
            direction /= norm
            new_pos = skel.nodes[node_id].pos + direction * step_length
            if np.min(np.linalg.norm(node_positions - new_pos[None, :], axis=1)) > step_length * 0.45:
                skel.add_node(new_pos, parent=node_id, radius=tip_radius)
                grew_any = True

        if not grew_any:
            break

    if add_roots and root_count > 0:
        for r_i in range(root_count):
            base_ang = (2.0 * math.pi * r_i / root_count) + rng.uniform(-0.22, 0.22)
            r_parent = 0
            cur_p = np.array([0.0, 0.0, 0.06], dtype=np.float64)
            segs = 4
            for s in range(1, segs + 1):
                t = s / segs
                ang = base_ang + rng.uniform(-0.25, 0.25) * t
                rad_step = (root_spread / segs)
                z_val = 0.06 * (1.0 - t) - root_depth * (t ** 1.35)
                cur_p = np.array([
                    cur_p[0] + math.cos(ang) * rad_step,
                    cur_p[1] + math.sin(ang) * rad_step,
                    z_val,
                ])
                r_parent = skel.add_node(cur_p, parent=r_parent, radius=tip_radius * 1.1, is_root=True)

    skel.finalize_topology(tip_radius=tip_radius)
    return skel


GOLDEN_ANGLE_RAD = math.pi * (3.0 - math.sqrt(5.0))


def phyllotaxis_points(
    count: int = 36,
    max_radius: float = 0.85,
    cup_height: float = 0.35,
    cup_power: float = 1.4,
    start_tilt_deg: float = 18.0,
    end_tilt_deg: float = 78.0,
) -> List[Tuple[np.ndarray, float, float, float]]:
    out: List[Tuple[np.ndarray, float, float, float]] = []
    if count <= 0:
        return out

    for i in range(count):
        t = (i + 0.5) / float(count)
        r = max_radius * math.sqrt(t)
        theta = i * GOLDEN_ANGLE_RAD
        z = cup_height * (1.0 - (t ** cup_power))
        pos = np.array([r * math.cos(theta), r * math.sin(theta), z], dtype=np.float64)
        tilt_deg = start_tilt_deg + (end_tilt_deg - start_tilt_deg) * t
        out.append((pos, theta, math.radians(tilt_deg), t))

    return out


class FloraMeshBuilder:
    def __init__(self) -> None:
        self._verts: List[np.ndarray] = []
        self._normals: List[np.ndarray] = []
        self._faces: List[np.ndarray] = []
        self._wind_r: List[np.ndarray] = []
        self._flutter_g: List[np.ndarray] = []
        self._part_id_b: List[np.ndarray] = []
        self._vert_count: int = 0
        self._canopy_centers: List[Tuple[np.ndarray, float]] = []
        self._foliage_points: List[Tuple[np.ndarray, float]] = []
        self._spray_centers: List[np.ndarray] = []
        self._palette: Optional[Dict[str, List[int]]] = None

    def set_palette(
        self,
        bark: Sequence[int],
        foliage: Sequence[int],
        bloom: Optional[Sequence[int]] = None,
        foliage_tip: Optional[Sequence[int]] = None,
    ) -> None:
        """Attach an optional RGB color palette (0-255) exported in glTF metadata."""
        def _rgb(vals: Sequence[int]) -> List[int]:
            return [int(max(0, min(255, round(v)))) for v in vals[:3]]

        pal: Dict[str, List[int]] = {
            "bark": _rgb(bark),
            "foliage": _rgb(foliage),
        }
        if foliage_tip is not None:
            pal["foliage_tip"] = _rgb(foliage_tip)
        if bloom is not None:
            pal["bloom"] = _rgb(bloom)
        self._palette = pal

    @property
    def triangle_count(self) -> int:
        return sum(len(f) for f in self._faces)

    def _append_part(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        normals: np.ndarray,
        wind_r: np.ndarray,
        flutter_g: np.ndarray,
        part_id_value: float,
    ) -> None:
        v_cnt = len(vertices)
        if v_cnt == 0 or len(faces) == 0:
            return
        self._verts.append(vertices.astype(np.float64))
        self._normals.append(normals.astype(np.float64))
        self._faces.append(faces.astype(np.int64) + self._vert_count)
        self._wind_r.append(np.clip(wind_r, 0.0, 1.0).astype(np.float64))
        self._flutter_g.append(np.clip(flutter_g, 0.0, 1.0).astype(np.float64))
        self._part_id_b.append(np.full(v_cnt, part_id_value, dtype=np.float64))
        self._vert_count += v_cnt

    def add_skeleton_branches(
        self,
        skeleton: BranchSkeleton,
        radial_segments: int = 6,
        part_id: float = 0.0,
    ) -> None:
        if not skeleton.nodes:
            return

        max_dist = max(1e-6, max(n.path_dist for n in skeleton.nodes))
        angles = np.linspace(0.0, 2.0 * math.pi, radial_segments, endpoint=False)
        cos_a = np.cos(angles)
        sin_a = np.sin(angles)

        for node in skeleton.nodes:
            if node.parent is None:
                continue
            p_node = skeleton.nodes[node.parent]
            p0 = p_node.pos
            p1 = node.pos
            vec = p1 - p0
            length = float(np.linalg.norm(vec))
            if length < 1e-6:
                continue

            tangent = vec / length
            ref = np.array([1.0, 0.0, 0.0]) if abs(tangent[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            ortho_u = np.cross(tangent, ref)
            ortho_u /= np.linalg.norm(ortho_u)
            ortho_v = np.cross(tangent, ortho_u)

            r0 = max(0.004, p_node.radius)
            r1 = max(0.003, node.radius)

            ring0 = p0[None, :] + r0 * (cos_a[:, None] * ortho_u[None, :] + sin_a[:, None] * ortho_v[None, :])
            ring1 = p1[None, :] + r1 * (cos_a[:, None] * ortho_u[None, :] + sin_a[:, None] * ortho_v[None, :])
            verts = np.vstack([ring0, ring1])

            n_ring = cos_a[:, None] * ortho_u[None, :] + sin_a[:, None] * ortho_v[None, :]
            normals = np.vstack([n_ring, n_ring])

            faces_list: List[List[int]] = []
            for j in range(radial_segments):
                jn = (j + 1) % radial_segments
                i0, i1 = j, jn
                i2, i3 = radial_segments + j, radial_segments + jn
                faces_list.append([i0, i1, i3])
                faces_list.append([i0, i3, i2])

            if node.is_tip:
                tip_center_idx = len(verts)
                verts = np.vstack([verts, p1[None, :]])
                normals = np.vstack([normals, tangent[None, :]])
                for j in range(radial_segments):
                    jn = (j + 1) % radial_segments
                    faces_list.append([radial_segments + j, radial_segments + jn, tip_center_idx])

            w0 = 0.0 if (p_node.is_root or p0[2] <= 0.02) else (p_node.path_dist / max_dist) ** 1.45
            w1 = 0.0 if (node.is_root or p1[2] <= 0.02) else (node.path_dist / max_dist) ** 1.45
            wind_arr = np.concatenate([
                np.full(radial_segments, w0),
                np.full(radial_segments, w1),
                np.array([w1]) if node.is_tip else np.empty(0),
            ])
            flutter_arr = np.zeros(len(verts), dtype=np.float64)

            self._append_part(
                vertices=verts,
                faces=np.asarray(faces_list, dtype=np.int64),
                normals=normals,
                wind_r=wind_arr,
                flutter_g=flutter_arr,
                part_id_value=part_id,
            )

    def add_welded_skeleton_branches(
        self,
        skeleton: BranchSkeleton,
        min_radial_segments: int = 4,
        max_radial_segments: int = 14,
        subdivisions_per_segment: int = 2,
        part_id: float = 0.0,
        pin_z_height: float = 0.25,
        flute_angles: Optional[Sequence[float]] = None,
        flute_strength: float = 0.0,
        flute_height: float = 2.2,
        bark_roughness: float = 0.0,
        seed: int = 0,
    ) -> None:
        """Sweep continuous spline-smoothed branch chains with parallel-transport welded rings."""
        if not skeleton.nodes:
            return

        n_nodes = len(skeleton.nodes)
        children: List[List[int]] = [[] for _ in range(n_nodes)]
        roots: List[int] = []
        for node in skeleton.nodes:
            if node.parent is None:
                roots.append(node.idx)
            else:
                children[node.parent].append(node.idx)

        max_dist = max(1e-6, max(n.path_dist for n in skeleton.nodes))
        max_rad = max(1e-4, max(n.radius for n in skeleton.nodes))
        min_rad = min(n.radius for n in skeleton.nodes)
        rad_span = max(1e-4, max_rad - min_rad)
        flutes = np.asarray(flute_angles, dtype=np.float64) if flute_angles is not None else np.empty(0)
        phase_offset = (seed % 997) * 0.137

        # Decompose skeleton into continuous chains (following thickest child, queuing side forks).
        chains: List[Tuple[List[int], bool]] = []
        queue: List[Tuple[List[int], bool]] = [([r], False) for r in roots]

        while queue:
            chain, is_side_fork = queue.pop(0)
            cur = chain[-1]
            while children[cur]:
                ch = children[cur]
                cur_is_root = skeleton.nodes[cur].is_root
                sorted_ch = sorted(
                    ch,
                    key=lambda cid: (
                        skeleton.nodes[cid].is_root == cur_is_root,
                        skeleton.nodes[cid].radius,
                        -cid,
                    ),
                    reverse=True,
                )
                main_c = sorted_ch[0]
                for side_c in sorted_ch[1:]:
                    queue.append(([cur, side_c], True))
                chain.append(main_c)
                cur = main_c
            if len(chain) >= 2:
                chains.append((chain, is_side_fork))

        def _catmull_rom_sample(pts: np.ndarray, vals: np.ndarray, subdivs: int) -> Tuple[np.ndarray, np.ndarray]:
            m = len(pts) - 1
            if m < 1:
                return pts, vals
            ext_p = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
            ext_v = np.vstack([2.0 * vals[0] - vals[1], vals, 2.0 * vals[-1] - vals[-2]])

            out_p: List[np.ndarray] = []
            out_v: List[np.ndarray] = []
            for seg in range(m):
                p0, p1, p2, p3 = ext_p[seg], ext_p[seg + 1], ext_p[seg + 2], ext_p[seg + 3]
                v1, v2 = ext_v[seg + 1], ext_v[seg + 2]
                steps = range(subdivs) if seg < m - 1 else range(subdivs + 1)
                for s in steps:
                    u = s / float(subdivs)
                    u2 = u * u
                    u3 = u2 * u
                    pos_u = 0.5 * (
                        (2.0 * p1)
                        + (-p0 + p2) * u
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
                    )
                    val_u = (1.0 - u) * v1 + u * v2
                    out_p.append(pos_u)
                    out_v.append(val_u)
            return np.asarray(out_p, dtype=np.float64), np.asarray(out_v, dtype=np.float64)

        for chain_ids, is_side_fork in chains:
            nodes_c = [skeleton.nodes[i] for i in chain_ids]
            pts = np.asarray([n.pos for n in nodes_c], dtype=np.float64)
            radii = np.asarray([n.radius for n in nodes_c], dtype=np.float64)
            pdists = np.asarray([n.path_dist for n in nodes_c], dtype=np.float64)

            # Seat side forks seamlessly inside the parent limb without poking through.
            if is_side_fork and len(nodes_c) >= 2:
                radii[0] = min(nodes_c[0].radius * 0.90, max(nodes_c[1].radius * 1.28, nodes_c[1].radius + 0.015))

            base_rad = float(radii[0])
            rad_t = np.clip((base_rad - min_rad) / rad_span, 0.0, 1.0)
            radial_segs = int(round(min_radial_segments + (max_radial_segments - min_radial_segments) * (rad_t ** 0.72)))
            radial_segs = max(min_radial_segments, min(max_radial_segments, radial_segs))

            subdivs = max(1, subdivisions_per_segment if base_rad >= max(0.05, max_rad * 0.16) else 1)
            vals = np.column_stack([radii, pdists])
            s_pts, s_vals = _catmull_rom_sample(pts, vals, subdivs=subdivs)
            s_radii = np.maximum(0.004, s_vals[:, 0])
            s_pdists = s_vals[:, 1]

            num_rings = len(s_pts)
            if num_rings < 2:
                continue

            # Compute ring tangents via central differences.
            tangents = np.zeros_like(s_pts)
            tangents[0] = s_pts[1] - s_pts[0]
            tangents[-1] = s_pts[-1] - s_pts[-2]
            if num_rings > 2:
                tangents[1:-1] = s_pts[2:] - s_pts[:-2]
            t_norms = np.maximum(1e-9, np.linalg.norm(tangents, axis=1, keepdims=True))
            tangents /= t_norms

            # Parallel-transport orthonormal frame (u, v, t) with u x v = t.
            t0 = tangents[0]
            ref = np.array([1.0, 0.0, 0.0]) if abs(t0[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
            u_vec = np.cross(t0, ref)
            u_vec /= max(1e-9, float(np.linalg.norm(u_vec)))
            v_vec = np.cross(t0, u_vec)

            angles = np.linspace(0.0, 2.0 * math.pi, radial_segs, endpoint=False)
            cos_a = np.cos(angles)
            sin_a = np.sin(angles)

            chain_is_root = all(n.is_root for n in nodes_c)
            # Determine effective pin distance along chain where Z crosses pin_z_height.
            pin_dist_ref = float(s_pdists[0])
            for k in range(num_rings):
                if s_pts[k, 2] <= pin_z_height:
                    pin_dist_ref = float(s_pdists[k])

            ring_verts: List[np.ndarray] = []
            ring_wind: List[np.ndarray] = []

            for k in range(num_rings):
                t_cur = tangents[k]
                if k > 0:
                    t_prev = tangents[k - 1]
                    rot_ax = np.cross(t_prev, t_cur)
                    sin_ang = float(np.linalg.norm(rot_ax))
                    cos_ang = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
                    if sin_ang > 1e-7:
                        u_vec = _rotate_vec(u_vec, rot_ax, math.atan2(sin_ang, cos_ang))
                    u_vec = u_vec - np.dot(u_vec, t_cur) * t_cur
                    u_vec /= max(1e-9, float(np.linalg.norm(u_vec)))
                    v_vec = np.cross(t_cur, u_vec)
                    v_vec /= max(1e-9, float(np.linalg.norm(v_vec)))

                center = s_pts[k]
                r_base = float(s_radii[k])
                r_verts = np.full(radial_segs, r_base, dtype=np.float64)

                # Ancient trunk buttress fluting on lower non-root segments.
                if (not chain_is_root) and len(flutes) > 0 and flute_strength > 0.0 and center[2] < flute_height:
                    flare_t = max(0.0, 1.0 - max(0.0, float(center[2])) / flute_height) ** 1.6
                    radial_dirs = cos_a[:, None] * u_vec[None, :] + sin_a[:, None] * v_vec[None, :]
                    az_ring = np.arctan2(radial_dirs[:, 1], radial_dirs[:, 0])
                    diff_a = np.arctan2(
                        np.sin(az_ring[:, None] - flutes[None, :]),
                        np.cos(az_ring[:, None] - flutes[None, :]),
                    )
                    flute_bump = np.sum(np.exp(-((diff_a / 0.34) ** 2)), axis=1)
                    r_verts *= 1.0 + flute_strength * flare_t * flute_bump

                # Continuous organic bark undulation without breaking welded seams.
                if bark_roughness > 0.0:
                    bark_wave = (
                        0.55 * np.sin(angles * 3.0 + float(s_pdists[k]) * 2.4 + phase_offset)
                        + 0.45 * np.cos(angles * 5.0 - float(s_pdists[k]) * 3.7 + phase_offset * 1.7)
                    )
                    r_verts *= 1.0 + bark_roughness * bark_wave

                ring_pts = center[None, :] + r_verts[:, None] * (cos_a[:, None] * u_vec[None, :] + sin_a[:, None] * v_vec[None, :])
                ring_verts.append(ring_pts)

                if chain_is_root or center[2] <= pin_z_height:
                    w_val = 0.0
                else:
                    denom = max(1e-6, max_dist - pin_dist_ref)
                    w_val = float(np.clip((s_pdists[k] - pin_dist_ref) / denom, 0.0, 1.0) ** 1.45)
                ring_wind.append(np.full(radial_segs, w_val, dtype=np.float64))

            verts = np.vstack(ring_verts)
            wind_arr = np.concatenate(ring_wind)

            faces_list: List[List[int]] = []
            for k in range(num_rings - 1):
                base0 = k * radial_segs
                base1 = (k + 1) * radial_segs
                for j in range(radial_segs):
                    jn = (j + 1) % radial_segs
                    i0, i1 = base0 + j, base0 + jn
                    i2, i3 = base1 + j, base1 + jn
                    faces_list.append([i0, i1, i3])
                    faces_list.append([i0, i3, i2])

            end_node = nodes_c[-1]
            if len(children[end_node.idx]) == 0:
                tip_idx = len(verts)
                verts = np.vstack([verts, s_pts[-1][None, :]])
                wind_arr = np.concatenate([wind_arr, np.array([wind_arr[-1]], dtype=np.float64)])
                last_base = (num_rings - 1) * radial_segs
                for j in range(radial_segs):
                    jn = (j + 1) % radial_segs
                    faces_list.append([last_base + j, last_base + jn, tip_idx])

            faces_arr = np.asarray(faces_list, dtype=np.int64)
            # Compute smooth area-weighted vertex normals across the welded chain.
            v_norms = np.zeros_like(verts)
            p_a = verts[faces_arr[:, 0]]
            p_b = verts[faces_arr[:, 1]]
            p_c = verts[faces_arr[:, 2]]
            f_cross = np.cross(p_b - p_a, p_c - p_a)
            np.add.at(v_norms, faces_arr[:, 0], f_cross)
            np.add.at(v_norms, faces_arr[:, 1], f_cross)
            np.add.at(v_norms, faces_arr[:, 2], f_cross)
            v_norms /= np.maximum(1e-9, np.linalg.norm(v_norms, axis=1, keepdims=True))

            self._append_part(
                vertices=verts,
                faces=faces_arr,
                normals=v_norms,
                wind_r=wind_arr,
                flutter_g=np.zeros(len(verts), dtype=np.float64),
                part_id_value=part_id,
            )

    def add_leaf_spray(
        self,
        origin: Sequence[float],
        twig_dir: Sequence[float],
        canopy_center: Sequence[float],
        leaf_count: int = 14,
        spray_radius: float = 0.48,
        leaf_length: float = 0.46,
        leaf_width: float = 0.30,
        wind_weight: float = 0.85,
        part_id: float = 0.5,
        droop: float = 0.09,
        sun_bias: float = 0.35,
        seed: int = 0,
    ) -> None:
        """Emit a phyllotactic 3D spray of V-folded double-sided leaf blades anchored on a twig."""
        if leaf_count <= 0:
            return

        rng = np.random.default_rng(seed)
        orig = np.asarray(origin, dtype=np.float64)
        self._spray_centers.append(orig.copy())
        c_center = np.asarray(canopy_center, dtype=np.float64)

        t_dir = np.asarray(twig_dir, dtype=np.float64)
        t_norm = float(np.linalg.norm(t_dir))
        if t_norm < 1e-6:
            t_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            t_dir = t_dir / t_norm

        outward = orig - c_center
        out_norm = float(np.linalg.norm(outward))
        out_dir = outward / out_norm if out_norm > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        ref = np.array([0.0, 0.0, 1.0]) if abs(t_dir[2]) < 0.90 else np.array([1.0, 0.0, 0.0])
        b_u = np.cross(ref, t_dir)
        b_u /= max(1e-9, float(np.linalg.norm(b_u)))
        b_v = np.cross(t_dir, b_u)

        verts_list: List[np.ndarray] = []
        norms_list: List[np.ndarray] = []
        faces_list: List[List[int]] = []
        wind_list: List[float] = []
        flut_list: List[float] = []

        theta0 = rng.uniform(0.0, 2.0 * math.pi)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        for i in range(leaf_count):
            frac = (i + 0.5) / float(leaf_count)
            theta = theta0 + i * GOLDEN_ANGLE_RAD
            radial_vec = math.cos(theta) * b_u + math.sin(theta) * b_v

            # Distribute petioles tightly along and around the twig tip.
            axial_off = (frac - 0.35) * spray_radius * 0.85 + rng.uniform(-0.04, 0.04)
            rad_off = spray_radius * (0.28 + 0.72 * math.sqrt(frac)) * rng.uniform(0.75, 1.15)
            leaf_orig = orig + t_dir * axial_off + radial_vec * rad_off

            # Blend twig forward, radial fan, outward crown normal, and phototropic sun lift.
            fwd = (
                0.55 * radial_vec
                + 0.45 * t_dir
                + 0.32 * out_dir
                + sun_bias * world_up
                + rng.uniform(-0.18, 0.18, size=3)
            )
            fwd /= max(1e-9, float(np.linalg.norm(fwd)))

            up_hint = 0.72 * world_up + 0.28 * out_dir
            side = np.cross(up_hint, fwd)
            if float(np.linalg.norm(side)) < 1e-5:
                side = np.cross(np.array([1.0, 0.0, 0.0]), fwd)
            side /= max(1e-9, float(np.linalg.norm(side)))
            leaf_up = np.cross(fwd, side)
            leaf_up /= max(1e-9, float(np.linalg.norm(leaf_up)))

            l_scale = rng.uniform(0.84, 1.18)
            w_scale = rng.uniform(0.85, 1.15)
            L = leaf_length * l_scale
            W = leaf_width * w_scale
            d_amt = droop * l_scale * (0.65 + 0.7 * frac)

            v0 = leaf_orig
            v1 = leaf_orig + fwd * (0.48 * L) - side * (0.50 * W) + leaf_up * (0.11 * W)
            v2 = leaf_orig + fwd * (0.48 * L) + side * (0.50 * W) + leaf_up * (0.11 * W)
            v3 = leaf_orig + fwd * L - leaf_up * d_amt

            bent_n = 0.65 * leaf_up + 0.35 * out_dir
            bent_n /= max(1e-9, float(np.linalg.norm(bent_n)))

            base_idx = len(verts_list)
            verts_list.extend([v0, v1, v2, v3])
            norms_list.extend([bent_n, bent_n, bent_n, bent_n])

            # Front faces point along +leaf_up; back faces have reversed winding.
            faces_list.extend([
                [base_idx + 0, base_idx + 1, base_idx + 3],
                [base_idx + 0, base_idx + 3, base_idx + 2],
                [base_idx + 0, base_idx + 3, base_idx + 1],
                [base_idx + 0, base_idx + 2, base_idx + 3],
            ])

            w_tip = min(1.0, wind_weight + 0.04)
            wind_list.extend([wind_weight, wind_weight, wind_weight, w_tip])
            flut_list.extend([0.15, 0.68, 0.68, 1.00])

            leaf_mid = 0.5 * (v0 + v3)
            self._foliage_points.append((leaf_mid, 0.5 * L))

        self._append_part(
            vertices=np.asarray(verts_list, dtype=np.float64),
            faces=np.asarray(faces_list, dtype=np.int64),
            normals=np.asarray(norms_list, dtype=np.float64),
            wind_r=np.asarray(wind_list, dtype=np.float64),
            flutter_g=np.asarray(flut_list, dtype=np.float64),
            part_id_value=part_id,
        )

    add_oak_leaf_spray = add_leaf_spray

    def add_conifer_bough_spray(
        self,
        start_pos: Sequence[float],
        end_pos: Sequence[float],
        canopy_center: Sequence[float],
        shoot_pairs: int = 4,
        needle_length: float = 0.52,
        needle_width: float = 0.17,
        spread_angle_deg: float = 42.0,
        drape_droop: float = 0.14,
        wind_start: float = 0.4,
        wind_end: float = 0.9,
        part_id: float = 0.5,
        add_terminal_tuft: bool = True,
        seed: int = 0,
    ) -> None:
        """Emit herringbone/pinnate V-folded conifer needle shoots along a bough segment."""
        start_p = np.asarray(start_pos, dtype=np.float64)
        end_p = np.asarray(end_pos, dtype=np.float64)
        self._spray_centers.append(0.5 * (start_p + end_p))
        c_center = np.asarray(canopy_center, dtype=np.float64)
        bough_vec = end_p - start_p
        seg_len = float(np.linalg.norm(bough_vec))
        if seg_len < 1e-6:
            return

        rng = np.random.default_rng(seed)
        fwd_b = bough_vec / seg_len
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        lat_b = np.cross(world_up, fwd_b)
        if float(np.linalg.norm(lat_b)) < 1e-5:
            lat_b = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float64), fwd_b)
        lat_b /= max(1e-9, float(np.linalg.norm(lat_b)))
        up_b = np.cross(fwd_b, lat_b)
        up_b /= max(1e-9, float(np.linalg.norm(up_b)))

        spread_rad = math.radians(spread_angle_deg)
        cos_sp = math.cos(spread_rad)
        sin_sp = math.sin(spread_rad)

        verts_list: List[np.ndarray] = []
        norms_list: List[np.ndarray] = []
        faces_list: List[List[int]] = []
        wind_list: List[float] = []
        flut_list: List[float] = []

        def _emit_shoot(
            shoot_orig: np.ndarray,
            s_fwd_raw: np.ndarray,
            s_up_hint: np.ndarray,
            L: float,
            W: float,
            droop_amt: float,
            w_val: float,
        ) -> None:
            s_fwd = s_fwd_raw / max(1e-9, float(np.linalg.norm(s_fwd_raw)))
            s_side = np.cross(s_up_hint, s_fwd)
            if float(np.linalg.norm(s_side)) < 1e-5:
                s_side = np.cross(np.array([1.0, 0.0, 0.0], dtype=np.float64), s_fwd)
            s_side /= max(1e-9, float(np.linalg.norm(s_side)))
            s_up = np.cross(s_fwd, s_side)
            s_up /= max(1e-9, float(np.linalg.norm(s_up)))

            v0 = shoot_orig
            v1 = shoot_orig + s_fwd * (0.42 * L) - s_side * (0.50 * W) + s_up * (0.14 * W)
            v2 = shoot_orig + s_fwd * (0.42 * L) + s_side * (0.50 * W) + s_up * (0.14 * W)
            v3 = shoot_orig + s_fwd * L - world_up * droop_amt

            out_v = shoot_orig - c_center
            out_n = float(np.linalg.norm(out_v))
            out_dir = out_v / out_n if out_n > 1e-5 else world_up
            bent_n = 0.65 * s_up + 0.35 * out_dir
            bent_n /= max(1e-9, float(np.linalg.norm(bent_n)))

            base_idx = len(verts_list)
            verts_list.extend([v0, v1, v2, v3])
            norms_list.extend([bent_n, bent_n, bent_n, bent_n])
            faces_list.extend([
                [base_idx + 0, base_idx + 1, base_idx + 3],
                [base_idx + 0, base_idx + 3, base_idx + 2],
                [base_idx + 0, base_idx + 3, base_idx + 1],
                [base_idx + 0, base_idx + 2, base_idx + 3],
            ])

            w_c = float(np.clip(w_val, 0.0, 1.0))
            w_tip = float(np.clip(w_val + 0.03, 0.0, 1.0))
            wind_list.extend([w_c, w_c, w_c, w_tip])
            flut_list.extend([0.15, 0.65, 0.65, 1.00])
            self._foliage_points.append((0.5 * (v0 + v3), 0.45 * L))

        if shoot_pairs > 0:
            ts = np.linspace(0.15, 0.95, shoot_pairs) if shoot_pairs > 1 else np.array([0.55])
            for idx_s, t in enumerate(ts):
                t_f = float(t)
                station = start_p + bough_vec * t_f
                w_t = wind_start + (wind_end - wind_start) * t_f
                taper = 1.0 - 0.18 * t_f
                L_st = needle_length * taper
                W_st = needle_width * (1.0 - 0.12 * t_f)

                for side_sign in (-1.0, 1.0):
                    ang_jit = rng.uniform(-0.14, 0.14)
                    c_a = math.cos(spread_rad + ang_jit)
                    s_a = math.sin(spread_rad + ang_jit)
                    s_fwd = (
                        c_a * fwd_b
                        + side_sign * s_a * lat_b
                        - rng.uniform(0.12, 0.28) * world_up
                        + rng.uniform(-0.08, 0.08) * up_b
                    )
                    up_hint = 0.72 * up_b + 0.28 * world_up
                    _emit_shoot(
                        shoot_orig=station + side_sign * lat_b * 0.02,
                        s_fwd_raw=s_fwd,
                        s_up_hint=up_hint,
                        L=L_st * rng.uniform(0.88, 1.12),
                        W=W_st * rng.uniform(0.88, 1.12),
                        droop_amt=drape_droop * taper * rng.uniform(0.85, 1.18),
                        w_val=w_t,
                    )

                if idx_s % 2 == 0:
                    # Upper sun-catching ridge shoot
                    _emit_shoot(
                        shoot_orig=station + up_b * 0.02,
                        s_fwd_raw=fwd_b + rng.uniform(0.28, 0.45) * up_b + rng.uniform(-0.14, 0.14) * lat_b,
                        s_up_hint=0.78 * up_b + 0.22 * world_up,
                        L=L_st * 0.85 * rng.uniform(0.90, 1.10),
                        W=W_st * 0.92,
                        droop_amt=drape_droop * 0.55,
                        w_val=w_t,
                    )
                else:
                    # Hanging lower evergreen curtain shoot
                    out_v = station - c_center
                    out_n = float(np.linalg.norm(out_v))
                    out_dir = out_v / out_n if out_n > 1e-5 else world_up
                    _emit_shoot(
                        shoot_orig=station - world_up * 0.03,
                        s_fwd_raw=0.55 * fwd_b - rng.uniform(0.62, 0.84) * world_up + rng.uniform(-0.22, 0.22) * lat_b,
                        s_up_hint=0.55 * fwd_b + 0.45 * out_dir,
                        L=L_st * 0.96 * rng.uniform(0.88, 1.12),
                        W=W_st * 0.95,
                        droop_amt=drape_droop * 1.10,
                        w_val=w_t,
                    )

        if add_terminal_tuft:
            for ang_deg in (0.0, 32.0, -32.0):
                ar = math.radians(ang_deg + rng.uniform(-5.0, 5.0))
                s_fwd = math.cos(ar) * fwd_b + math.sin(ar) * lat_b + rng.uniform(0.08, 0.20) * up_b
                _emit_shoot(
                    shoot_orig=end_p,
                    s_fwd_raw=s_fwd,
                    s_up_hint=0.75 * up_b + 0.25 * world_up,
                    L=needle_length * 0.88 * rng.uniform(0.90, 1.08),
                    W=needle_width * 0.90,
                    droop_amt=drape_droop * 0.72,
                    w_val=wind_end,
                )

        self._append_part(
            vertices=np.asarray(verts_list, dtype=np.float64),
            faces=np.asarray(faces_list, dtype=np.int64),
            normals=np.asarray(norms_list, dtype=np.float64),
            wind_r=np.asarray(wind_list, dtype=np.float64),
            flutter_g=np.asarray(flut_list, dtype=np.float64),
            part_id_value=part_id,
        )

    def add_foliage_cluster(
        self,
        center: Sequence[float],
        radii: Sequence[float] = (0.55, 0.55, 0.42),
        subdivisions: int = 1,
        wind_weight: float = 0.85,
        part_id: float = 0.5,
        noise_amount: float = 0.08,
        seed: int = 0,
    ) -> None:
        c = np.asarray(center, dtype=np.float64)
        rad = np.asarray(radii, dtype=np.float64)

        sph = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
        verts = sph.vertices.copy()

        if noise_amount > 0.0:
            rng = np.random.default_rng(seed)
            jitter = 1.0 + rng.uniform(-noise_amount, noise_amount, size=(len(verts), 1))
            verts *= jitter

        norms = verts.copy()
        norms /= np.maximum(1e-9, np.linalg.norm(norms, axis=1, keepdims=True))

        verts_world = c[None, :] + verts * rad[None, :]
        radial_norm = np.linalg.norm(verts, axis=1)
        flutter = np.clip(0.35 + 0.65 * (radial_norm / max(1e-6, radial_norm.max())), 0.0, 1.0)
        wind = np.full(len(verts_world), wind_weight, dtype=np.float64)

        self._canopy_centers.append((c, float(np.mean(rad))))
        self._append_part(
            vertices=verts_world,
            faces=sph.faces,
            normals=norms,
            wind_r=wind,
            flutter_g=flutter,
            part_id_value=part_id,
        )

    def add_blade_frond(
        self,
        origin: Sequence[float],
        azimuth_rad: float,
        tilt_rad: float,
        length: float = 0.75,
        width: float = 0.16,
        arch_droop: float = 0.22,
        segments: int = 4,
        wind_weight: float = 0.8,
        part_id: float = 0.5,
    ) -> None:
        orig = np.asarray(origin, dtype=np.float64)
        dir_xy = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0])
        side_xy = np.array([-math.sin(azimuth_rad), math.cos(azimuth_rad), 0.0])
        up_z = np.array([0.0, 0.0, 1.0])

        launch = math.sin(tilt_rad) * dir_xy + math.cos(tilt_rad) * up_z

        verts_list: List[np.ndarray] = []
        norms_list: List[np.ndarray] = []
        wind_list: List[float] = []
        flut_list: List[float] = []

        for i in range(segments + 1):
            t = i / float(segments)
            w_t = width * math.sin(math.pi * (t ** 0.75)) if i < segments else 0.0
            ridge_h = 0.025 * width * (1.0 - t)

            spine_pt = orig + launch * (length * t) - up_z * (arch_droop * (t ** 2.1))
            tangent = launch * length - up_z * (2.1 * arch_droop * t)
            tangent /= max(1e-9, np.linalg.norm(tangent))
            face_n = np.cross(side_xy, tangent)
            face_n /= max(1e-9, np.linalg.norm(face_n))

            if i == segments:
                verts_list.append(spine_pt)
                norms_list.append(face_n)
                wind_list.append(wind_weight)
                flut_list.append(1.0)
            else:
                p_l = spine_pt - side_xy * (0.5 * w_t)
                p_c = spine_pt + face_n * ridge_h
                p_r = spine_pt + side_xy * (0.5 * w_t)
                for pt, edge_boost in ((p_l, 0.25), (p_c, 0.0), (p_r, 0.25)):
                    verts_list.append(pt)
                    norms_list.append(face_n)
                    wind_list.append(wind_weight * (t ** 1.3))
                    flut_list.append(min(1.0, (t ** 1.1) + edge_boost * t))

        faces_list: List[List[int]] = []
        for i in range(segments - 1):
            r0 = i * 3
            r1 = (i + 1) * 3
            for a, b, c in ((r0, r0 + 1, r1 + 1), (r0, r1 + 1, r1), (r0 + 1, r0 + 2, r1 + 2), (r0 + 1, r1 + 2, r1 + 1)):
                faces_list.append([a, b, c])
                faces_list.append([a, c, b])

        tip_idx = len(verts_list) - 1
        last_row = (segments - 1) * 3
        for a, b, c in ((last_row, last_row + 1, tip_idx), (last_row + 1, last_row + 2, tip_idx)):
            faces_list.append([a, b, c])
            faces_list.append([a, c, b])

        self._append_part(
            vertices=np.asarray(verts_list, dtype=np.float64),
            faces=np.asarray(faces_list, dtype=np.int64),
            normals=np.asarray(norms_list, dtype=np.float64),
            wind_r=np.asarray(wind_list, dtype=np.float64),
            flutter_g=np.asarray(flut_list, dtype=np.float64),
            part_id_value=part_id,
        )

    def add_blossom_rosette(
        self,
        center: Sequence[float],
        normal_dir: Sequence[float] = (0.0, 0.0, 1.0),
        radius: float = 0.065,
        petal_count: int = 5,
        cup_angle_deg: float = 34.0,
        wind_weight: float = 0.90,
        part_id: float = 1.0,
        seed: int = 0,
    ) -> None:
        """Emit a cupped multi-petal 3D blossom rosette oriented around normal_dir."""
        if petal_count <= 0:
            return
        rng = np.random.default_rng(seed)
        c = np.asarray(center, dtype=np.float64)
        n_dir = np.asarray(normal_dir, dtype=np.float64)
        n_norm = float(np.linalg.norm(n_dir))
        n_dir = n_dir / n_norm if n_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        ref = np.array([0.0, 0.0, 1.0]) if abs(n_dir[2]) < 0.90 else np.array([1.0, 0.0, 0.0])
        b_u = np.cross(ref, n_dir)
        b_u /= max(1e-9, float(np.linalg.norm(b_u)))
        b_v = np.cross(n_dir, b_u)

        cup_rad = math.radians(cup_angle_deg)
        cos_c, sin_c = math.cos(cup_rad), math.sin(cup_rad)
        theta0 = rng.uniform(0.0, 2.0 * math.pi)

        verts_list: List[np.ndarray] = []
        norms_list: List[np.ndarray] = []
        faces_list: List[List[int]] = []
        wind_list: List[float] = []
        flut_list: List[float] = []

        for i in range(petal_count):
            theta = theta0 + (2.0 * math.pi * i / petal_count) + rng.uniform(-0.14, 0.14)
            rad_dir = math.cos(theta) * b_u + math.sin(theta) * b_v
            fwd = cos_c * rad_dir + sin_c * n_dir
            fwd /= max(1e-9, float(np.linalg.norm(fwd)))
            side = np.cross(n_dir, fwd)
            if float(np.linalg.norm(side)) < 1e-5:
                side = b_v
            side /= max(1e-9, float(np.linalg.norm(side)))
            p_up = np.cross(fwd, side)
            p_up /= max(1e-9, float(np.linalg.norm(p_up)))

            L = radius * rng.uniform(0.90, 1.12)
            W = L * 0.74
            v0 = c + n_dir * (0.08 * radius)
            v1 = c + fwd * (0.58 * L) - side * (0.50 * W) + p_up * (0.14 * W)
            v2 = c + fwd * (0.58 * L) + side * (0.50 * W) + p_up * (0.14 * W)
            v3 = c + fwd * L + n_dir * (0.06 * L)

            base_idx = len(verts_list)
            verts_list.extend([v0, v1, v2, v3])
            norms_list.extend([p_up, p_up, p_up, p_up])
            faces_list.extend([
                [base_idx + 0, base_idx + 1, base_idx + 3],
                [base_idx + 0, base_idx + 3, base_idx + 2],
                [base_idx + 0, base_idx + 3, base_idx + 1],
                [base_idx + 0, base_idx + 2, base_idx + 3],
            ])
            w_tip = min(1.0, wind_weight + 0.03)
            wind_list.extend([wind_weight, wind_weight, wind_weight, w_tip])
            flut_list.extend([0.25, 0.72, 0.72, 1.00])

        self._foliage_points.append((c.copy(), radius))
        self._append_part(
            vertices=np.asarray(verts_list, dtype=np.float64),
            faces=np.asarray(faces_list, dtype=np.int64),
            normals=np.asarray(norms_list, dtype=np.float64),
            wind_r=np.asarray(wind_list, dtype=np.float64),
            flutter_g=np.asarray(flut_list, dtype=np.float64),
            part_id_value=part_id,
        )

    def add_berry_cluster(
        self,
        center: Sequence[float],
        count: int = 3,
        berry_radius: float = 0.032,
        spread: float = 0.038,
        wind_weight: float = 0.80,
        part_id: float = 1.0,
        seed: int = 0,
    ) -> None:
        """Emit a compact cluster of faceted outward-wound octahedron berries."""
        if count <= 0:
            return
        rng = np.random.default_rng(seed)
        c = np.asarray(center, dtype=np.float64)
        unit_verts = np.array([
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ], dtype=np.float64)
        unit_faces = np.array([
            [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
            [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        ], dtype=np.int64)

        verts_chunks: List[np.ndarray] = []
        norms_chunks: List[np.ndarray] = []
        faces_chunks: List[np.ndarray] = []

        for i in range(count):
            off = rng.uniform(-spread, spread, size=3)
            off[2] = abs(off[2]) * 0.65
            rad = berry_radius * rng.uniform(0.84, 1.18)
            verts_chunks.append((c + off)[None, :] + unit_verts * rad)
            norms_chunks.append(unit_verts.copy())
            faces_chunks.append(unit_faces + i * 6)

        verts = np.vstack(verts_chunks)
        norms = np.vstack(norms_chunks)
        faces = np.vstack(faces_chunks)
        wind = np.full(len(verts), wind_weight, dtype=np.float64)
        flut = np.full(len(verts), 0.45, dtype=np.float64)

        self._foliage_points.append((c.copy(), berry_radius + spread))
        self._append_part(
            vertices=verts,
            faces=faces,
            normals=norms,
            wind_r=wind,
            flutter_g=flut,
            part_id_value=part_id,
        )

    def project_foliage_normals(
        self,
        mode: str = "ellipsoid",
        blend: float = 0.90,
        up_bias: float = 0.25,
        center: Optional[Sequence[float]] = None,
        radii: Optional[Sequence[float]] = None,
        lobe_centers: Optional[Sequence[Sequence[float]]] = None,
        lobe_weight: float = 0.42,
        part_id_min: float = 0.25,
    ) -> None:
        """Project smooth proxy-volume normals onto foliage vertices (leaves wood normals untouched)."""
        if not self._verts:
            return

        targets: List[Tuple[int, np.ndarray]] = []
        f_chunks: List[np.ndarray] = []
        for idx_p, part_b in enumerate(self._part_id_b):
            mask = part_b >= part_id_min
            if np.any(mask):
                targets.append((idx_p, mask))
                f_chunks.append(self._verts[idx_p][mask])

        if not targets:
            return

        def _norm_rows(arr: np.ndarray) -> np.ndarray:
            return arr / np.maximum(1e-9, np.linalg.norm(arr, axis=1, keepdims=True))

        f_verts = np.vstack(f_chunks)
        f_min = f_verts.min(axis=0)
        f_max = f_verts.max(axis=0)
        span = np.maximum(f_max - f_min, 0.25)

        if center is None:
            c = np.array([
                0.5 * (f_min[0] + f_max[0]),
                0.5 * (f_min[1] + f_max[1]),
                f_min[2] + 0.38 * span[2],
            ], dtype=np.float64)
        else:
            c = np.asarray(center, dtype=np.float64)

        if radii is None:
            r = np.maximum(0.25, 0.5 * span)
        else:
            r = np.maximum(0.25, np.asarray(radii, dtype=np.float64))

        mode_l = mode.lower().strip()
        up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        if mode_l in ("ellipsoid", "lobe"):
            n_global = _norm_rows((f_verts - c[None, :]) / (r[None, :] ** 2))
            lobes_seq = lobe_centers if (lobe_centers is not None and len(lobe_centers) > 0) else self._spray_centers
            if mode_l == "lobe" and len(lobes_seq) > 0:
                lobes_arr = np.asarray(lobes_seq, dtype=np.float64)
                diff = f_verts[:, None, :] - lobes_arr[None, :, :]
                dist2 = np.sum(diff * diff, axis=2)
                sigma = max(0.8, 0.28 * float(np.mean(span[:2])))
                logits = -dist2 / (2.0 * sigma * sigma)
                logits -= logits.max(axis=1, keepdims=True)
                w_k = np.exp(logits)
                w_k /= np.maximum(1e-9, w_k.sum(axis=1, keepdims=True))
                d_unit = diff / np.maximum(1e-9, np.sqrt(dist2)[..., None])
                n_lobe = _norm_rows(np.sum(w_k[..., None] * d_unit, axis=1))
                lw = float(np.clip(lobe_weight, 0.0, 1.0))
                n_proj = _norm_rows((1.0 - lw) * n_global + lw * n_lobe + up_bias * up_vec[None, :])
            else:
                n_proj = _norm_rows(n_global + up_bias * up_vec[None, :])
        elif mode_l == "cone":
            cx = 0.5 * (f_min[0] + f_max[0])
            cy = 0.5 * (f_min[1] + f_max[1])
            z_base = float(f_min[2])
            height_c = max(0.5, float(f_max[2] - z_base))
            r_base = max(0.25, 0.5 * float(np.mean(span[:2])))
            slope = r_base / height_c

            dx = f_verts[:, 0] - cx
            dy = f_verts[:, 1] - cy
            r_xy = np.sqrt(dx * dx + dy * dy)
            rad_xy = np.zeros_like(f_verts)
            valid_xy = r_xy > 1e-4
            rad_xy[valid_xy, 0] = dx[valid_xy] / r_xy[valid_xy]
            rad_xy[valid_xy, 1] = dy[valid_xy] / r_xy[valid_xy]
            rad_xy[~valid_xy, 2] = 1.0

            z_t = np.clip((f_verts[:, 2] - z_base) / height_c, 0.0, 1.0)
            z_lift = slope + up_bias + 0.45 * (z_t ** 3)
            n_proj = _norm_rows(rad_xy + z_lift[:, None] * up_vec[None, :])
        elif mode_l == "hemisphere":
            c_hemi = np.array([
                0.5 * (f_min[0] + f_max[0]),
                0.5 * (f_min[1] + f_max[1]),
                f_min[2],
            ], dtype=np.float64)
            n_proj = _norm_rows(_norm_rows(f_verts - c_hemi[None, :]) + up_bias * up_vec[None, :])
        else:
            raise ValueError(f"Unsupported normal projection mode: {mode!r}")

        b_mix = float(np.clip(blend, 0.0, 1.0))
        cursor = 0
        for idx_p, mask in targets:
            cnt = int(np.sum(mask))
            n_slice = n_proj[cursor:cursor + cnt]
            cursor += cnt
            n_orig = self._normals[idx_p][mask]
            self._normals[idx_p][mask] = _norm_rows((1.0 - b_mix) * n_orig + b_mix * n_slice)

    def bake_and_build_mesh(self, ao_strength: float = 0.65) -> trimesh.Trimesh:
        if not self._verts:
            return trimesh.Trimesh()

        verts = np.vstack(self._verts)
        faces = np.vstack(self._faces)
        normals = np.vstack(self._normals)
        r_wind = np.concatenate(self._wind_r)
        g_flut = np.concatenate(self._flutter_g)
        b_id = np.concatenate(self._part_id_b)

        z_min = float(verts[:, 2].min())
        z_max = max(z_min + 1e-4, float(verts[:, 2].max()))
        z_norm = np.clip((verts[:, 2] - z_min) / (z_max - z_min), 0.0, 1.0)

        sky_vis = 0.55 + 0.25 * z_norm + 0.20 * np.clip(normals[:, 2], -0.5, 1.0)

        if self._foliage_points:
            f_pts = np.asarray([fp[0] for fp in self._foliage_points], dtype=np.float64)
            grid_shape = (28, 28, 24)
            nx, ny, nz = grid_shape
            g_min = verts.min(axis=0) - 0.5
            g_max = verts.max(axis=0) + 0.5
            g_span = np.maximum(g_max - g_min, 1e-3)

            f_norm = np.clip((f_pts - g_min[None, :]) / g_span[None, :], 0.0, 0.9999)
            fx = np.minimum(nx - 1, (f_norm[:, 0] * nx).astype(np.int64))
            fy = np.minimum(ny - 1, (f_norm[:, 1] * ny).astype(np.int64))
            fz = np.minimum(nz - 1, (f_norm[:, 2] * nz).astype(np.int64))

            dens = np.zeros(grid_shape, dtype=np.float64)
            np.add.at(dens, (fx, fy, fz), 1.0)
            dens = np.tanh(dens / 3.2)

            for _ in range(2):
                for ax in range(3):
                    pad_w = [(0, 0)] * 3
                    pad_w[ax] = (1, 1)
                    padded = np.pad(dens, pad_w, mode="constant", constant_values=0.0)
                    s_lo = [slice(None)] * 3
                    s_mid = [slice(None)] * 3
                    s_hi = [slice(None)] * 3
                    s_lo[ax] = slice(0, -2)
                    s_mid[ax] = slice(1, -1)
                    s_hi[ax] = slice(2, None)
                    dens = 0.25 * padded[tuple(s_lo)] + 0.50 * padded[tuple(s_mid)] + 0.25 * padded[tuple(s_hi)]

            ray_dirs = np.array(
                [
                    [0.0, 0.0, 1.0],
                    [0.45, 0.0, 0.89],
                    [-0.45, 0.0, 0.89],
                    [0.0, 0.45, 0.89],
                    [0.0, -0.45, 0.89],
                    [0.52, 0.52, 0.68],
                    [-0.52, 0.52, 0.68],
                    [-0.52, -0.52, 0.68],
                    [0.52, -0.52, 0.68],
                ],
                dtype=np.float64,
            )
            ray_dirs /= np.linalg.norm(ray_dirs, axis=1, keepdims=True)
            scale_d = max(0.25, float(np.mean(g_span[:2])) / 11.0)
            step_dists = np.linspace(0.35, 4.2, 6) * scale_d

            sample_pts = (
                verts[:, None, None, :]
                + ray_dirs[None, :, None, :] * step_dists[None, None, :, None]
            )
            g_dims = np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)
            coords = (sample_pts - g_min[None, None, None, :]) / g_span[None, None, None, :] * g_dims[None, None, None, :]
            ijk = np.rint(coords).astype(np.int64)
            in_bounds = (
                (ijk[..., 0] >= 0) & (ijk[..., 0] < nx)
                & (ijk[..., 1] >= 0) & (ijk[..., 1] < ny)
                & (ijk[..., 2] >= 0) & (ijk[..., 2] < nz)
            )
            ic0 = np.clip(ijk[..., 0], 0, nx - 1)
            ic1 = np.clip(ijk[..., 1], 0, ny - 1)
            ic2 = np.clip(ijk[..., 2], 0, nz - 1)
            sampled = np.where(in_bounds, dens[ic0, ic1, ic2], 0.0)

            sky_trans = np.exp(-5.4 * sampled.mean(axis=2)).mean(axis=1)
            norm_vis = 0.72 + 0.14 * z_norm + 0.14 * np.clip(normals[:, 2], -0.4, 1.0)
            ao = norm_vis * ((1.0 - ao_strength) + ao_strength * sky_trans)
        elif self._canopy_centers:
            c_pts = np.asarray([c[0] for c in self._canopy_centers], dtype=np.float64)
            c_rads = np.asarray([c[1] for c in self._canopy_centers], dtype=np.float64)
            canopy_centroid = c_pts.mean(axis=0)
            crown_radius = max(0.25, float(np.max(np.linalg.norm(c_pts - canopy_centroid[None, :], axis=1) + c_rads)))
            dist_from_core = np.linalg.norm(verts - canopy_centroid[None, :], axis=1) / crown_radius
            core_occlusion = np.clip(dist_from_core, 0.25, 1.0)
            ao = sky_vis * ((1.0 - ao_strength) + ao_strength * core_occlusion)
        else:
            ao = sky_vis

        ao_clamped = np.clip(ao, 0.22, 1.0)

        rgba = np.stack(
            [
                np.round(r_wind * 255.0),
                np.round(g_flut * 255.0),
                np.round(b_id * 255.0),
                np.round(ao_clamped * 255.0),
            ],
            axis=1,
        ).astype(np.uint8)

        mesh = trimesh.Trimesh(
            vertices=verts,
            faces=faces,
            vertex_normals=normals,
            vertex_colors=rgba,
            process=False,
        )
        if self._palette is not None:
            mesh.metadata["florashmora_palette"] = dict(self._palette)
        return mesh

    def export_glb(self, output_path: str | Path, ao_strength: float = 0.65) -> Path:
        mesh = self.bake_and_build_mesh(ao_strength=ao_strength)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        glb_bytes = trimesh.exchange.gltf.export_glb(mesh, include_normals=True)
        out.write_bytes(glb_bytes)
        return out

    def export_ply(self, output_path: str | Path, ao_strength: float = 0.65) -> Path:
        mesh = self.bake_and_build_mesh(ao_strength=ao_strength)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(out), file_type="ply")
        return out


if __name__ == "__main__":
    skel = generate_space_colonization(
        trunk_height=1.4,
        crown_center=(0.0, 0.0, 2.3),
        crown_radii=(1.35, 1.35, 0.95),
        attractor_count=180,
        seed=12,
    )

    builder = FloraMeshBuilder()
    builder.add_skeleton_branches(skel, radial_segments=6, part_id=0.0)

    max_p = max(1e-6, max(n.path_dist for n in skel.nodes))
    for i, node in enumerate(skel.nodes):
        if node.is_tip and not node.is_root:
            w = (node.path_dist / max_p) ** 1.35
            builder.add_foliage_cluster(
                center=node.pos,
                radii=(0.48, 0.48, 0.36),
                subdivisions=1,
                wind_weight=w,
                part_id=0.5,
                seed=100 + i,
            )

    saved = builder.export_glb("dist/flora_smoke_tree.glb")
    print(f"Exported {saved} ({builder.triangle_count} triangles) successfully.")
