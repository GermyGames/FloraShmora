#!/usr/bin/env python3
"""
inspect_flora.py — Closed-loop 4-panel visual diagnostic & triangle-budget
renderer for FloraShmora.

Supports binary glTF 2.0 (.glb) and PLY (.ply) assets with RGBA vertex colors:
  - R: Primary structural wind-sway weight (0.0 anchored -> 1.0 tips)
  - G: Secondary leaf/tip flutter weight
  - B: Sub-part material ID (0.0 = wood/bark, 0.5 = foliage, 1.0 = blossom)
  - A: Baked Ambient Occlusion (0.22..1.0)

Uses pure NumPy + Pillow software rasterization (zero OpenGL/X11 dependencies).

Usage:
  python scripts/inspect_flora.py dist/flora_smoke_tree.glb --out preview.png --budget 800
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

BG_MAIN = (18, 20, 24)
BG_CARD = (26, 29, 36)
BG_VIEW = (21, 24, 30)
BORDER_COL = (56, 62, 76)
GRID_MINOR = (32, 36, 45)
GRID_MAJOR = (46, 52, 65)

TEXT_PRIMARY = (238, 241, 246)
TEXT_MUTED = (145, 154, 172)

COL_PASS = (80, 210, 160)
COL_WARN = (240, 195, 75)
COL_FAIL = (255, 65, 85)
COL_SLICE_EDGE = (145, 225, 185)

MAT_BARK_RGB = np.array([138, 98, 72], dtype=np.float64)
MAT_LEAF_RGB = np.array([86, 178, 102], dtype=np.float64)
MAT_BLOOM_RGB = np.array([238, 128, 162], dtype=np.float64)


@dataclass
class FloraAuditReport:
    filename: str
    triangle_count: int
    vertex_count: int
    budget_limit: int
    wood_triangles: int
    foliage_triangles: int
    blossom_triangles: int
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    extents: np.ndarray
    has_vertex_colors: bool
    wind_min: float
    wind_max: float
    ground_wind_max: float
    flutter_max: float
    ao_min: float
    ao_max: float
    has_custom_normals: bool
    foliage_normal_nz_mean: float
    vertex_rgba_float: np.ndarray


def _get_cached_vertex_normals(mesh: trimesh.Trimesh) -> np.ndarray | None:
    """Return exported/cached vertex normals without triggering scipy sparse fallback."""
    cache = getattr(mesh, "_cache", None)
    if cache is None or not hasattr(cache, "cache"):
        return None
    vn = cache.cache.get("vertex_normals")
    if vn is None or len(vn) != len(mesh.vertices):
        return None
    return np.asarray(vn, dtype=np.float64)


def _extract_merged_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            return trimesh.Trimesh()
        if len(meshes) == 1:
            return meshes[0]
        cached_vns = [_get_cached_vertex_normals(m) for m in meshes]
        merged = trimesh.util.concatenate(meshes)
        if all(vn is not None for vn in cached_vns):
            merged._cache["vertex_normals"] = np.vstack([vn for vn in cached_vns if vn is not None])
        for m in meshes:
            if isinstance(m.metadata, dict) and "florashmora_palette" in m.metadata:
                merged.metadata["florashmora_palette"] = dict(m.metadata["florashmora_palette"])
                break
        return merged
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    return trimesh.Trimesh()


def audit_flora(
    mesh: trimesh.Trimesh,
    filename: str = "plant.glb",
    budget_limit: int = 800,
) -> FloraAuditReport:
    v_cnt = len(mesh.vertices)
    f_cnt = len(mesh.faces)

    if v_cnt == 0 or f_cnt == 0:
        zeros = np.zeros(3)
        return FloraAuditReport(
            filename=filename,
            triangle_count=0,
            vertex_count=0,
            budget_limit=budget_limit,
            wood_triangles=0,
            foliage_triangles=0,
            blossom_triangles=0,
            bounds_min=zeros,
            bounds_max=zeros,
            extents=zeros,
            has_vertex_colors=False,
            wind_min=0.0,
            wind_max=0.0,
            ground_wind_max=0.0,
            flutter_max=0.0,
            ao_min=1.0,
            ao_max=1.0,
            has_custom_normals=False,
            foliage_normal_nz_mean=0.0,
            vertex_rgba_float=np.ones((0, 4)),
        )

    b_min, b_max = mesh.bounds
    extents = mesh.extents

    has_vc = (
        hasattr(mesh.visual, "vertex_colors")
        and mesh.visual.vertex_colors is not None
        and len(mesh.visual.vertex_colors) == v_cnt
    )
    if has_vc:
        raw_vc = np.asarray(mesh.visual.vertex_colors, dtype=np.float64)
        if raw_vc.max() > 1.0:
            raw_vc /= 255.0
        if raw_vc.shape[1] == 3:
            raw_vc = np.hstack([raw_vc, np.ones((v_cnt, 1))])
        rgba = np.clip(raw_vc[:, :4], 0.0, 1.0)
    else:
        rgba = np.column_stack([
            np.zeros(v_cnt),
            np.zeros(v_cnt),
            np.full(v_cnt, 0.5),
            np.ones(v_cnt),
        ])

    r_wind = rgba[:, 0]
    g_flut = rgba[:, 1]
    b_id = rgba[:, 2]
    a_ao = rgba[:, 3]

    face_b = b_id[mesh.faces].mean(axis=1)
    wood_tris = int(np.sum(face_b < 0.25))
    foliage_tris = int(np.sum((face_b >= 0.25) & (face_b < 0.75)))
    blossom_tris = int(np.sum(face_b >= 0.75))

    z_coords = mesh.vertices[:, 2]
    z_pin_thresh = max(0.04, float(b_min[2]) + 0.04 * max(0.1, float(extents[2])))
    ground_mask = z_coords <= z_pin_thresh
    ground_wind_max = float(r_wind[ground_mask].max()) if np.any(ground_mask) else float(r_wind.min())

    cached_vn = _get_cached_vertex_normals(mesh)
    has_custom_normals = cached_vn is not None
    foliage_nz_mean = 0.0
    if cached_vn is not None:
        foliage_mask = b_id >= 0.25
        if np.any(foliage_mask):
            foliage_nz_mean = float(cached_vn[foliage_mask, 2].mean())

    return FloraAuditReport(
        filename=filename,
        triangle_count=f_cnt,
        vertex_count=v_cnt,
        budget_limit=budget_limit,
        wood_triangles=wood_tris,
        foliage_triangles=foliage_tris,
        blossom_triangles=blossom_tris,
        bounds_min=b_min,
        bounds_max=b_max,
        extents=extents,
        has_vertex_colors=has_vc,
        wind_min=float(r_wind.min()),
        wind_max=float(r_wind.max()),
        ground_wind_max=ground_wind_max,
        flutter_max=float(g_flut.max()),
        ao_min=float(a_ao.min()),
        ao_max=float(a_ao.max()),
        has_custom_normals=has_custom_normals,
        foliage_normal_nz_mean=foliage_nz_mean,
        vertex_rgba_float=rgba,
    )


def _viridis_lut(t: np.ndarray) -> np.ndarray:
    t_c = np.clip(t, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    colors = np.array([
        [68.0,   1.0,  84.0],
        [59.0,  82.0, 139.0],
        [33.0, 145.0, 140.0],
        [94.0, 201.0,  98.0],
        [253.0, 231.0, 37.0],
    ])
    r = np.interp(t_c, stops, colors[:, 0])
    g = np.interp(t_c, stops, colors[:, 1])
    b = np.interp(t_c, stops, colors[:, 2])
    return np.stack([r, g, b], axis=1)


def _rotation_matrix_view(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    rz = np.array([
        [cy, -sy, 0.0],
        [sy,  cy, 0.0],
        [0.0, 0.0, 1.0],
    ])
    base = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ])
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0,  cp, -sp],
        [0.0,  sp,  cp],
    ])
    return rx @ base @ rz


def render_flora_view(
    mesh: trimesh.Trimesh,
    rgba_float: np.ndarray,
    size: Tuple[int, int],
    yaw_deg: float,
    pitch_deg: float,
    mode: str = "stylized",
    max_faces: int = 16000,
) -> Image.Image:
    w, h = size
    img = Image.new("RGB", (w, h), BG_VIEW)
    draw = ImageDraw.Draw(img)

    if len(mesh.faces) == 0:
        return img

    faces = mesh.faces
    geom_normals = mesh.face_normals
    cached_vn = _get_cached_vertex_normals(mesh)
    if cached_vn is not None:
        shade_raw = cached_vn[faces].mean(axis=1)
        shade_norms = np.maximum(1e-9, np.linalg.norm(shade_raw, axis=1, keepdims=True))
        shade_normals = shade_raw / shade_norms
    else:
        shade_normals = geom_normals

    if len(faces) > max_faces:
        step = math.ceil(len(faces) / max_faces)
        faces = faces[::step]
        geom_normals = geom_normals[::step]
        shade_normals = shade_normals[::step]

    rot = _rotation_matrix_view(yaw_deg, pitch_deg)
    center = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
    verts_cam = (mesh.vertices - center) @ rot.T
    geom_normals_cam = geom_normals @ rot.T
    shade_normals_cam = shade_normals @ rot.T

    min_xy = verts_cam[:, :2].min(axis=0)
    max_xy = verts_cam[:, :2].max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-4)
    pad = 18.0
    scale = min((w - 2 * pad) / span[0], (h - 2 * pad) / span[1])

    mid_xy = 0.5 * (min_xy + max_xy)
    sx = (verts_cam[:, 0] - mid_xy[0]) * scale + (w * 0.5)
    sy = -(verts_cam[:, 1] - mid_xy[1]) * scale + (h * 0.5)
    sz = verts_cam[:, 2]

    tri_x = sx[faces]
    tri_y = sy[faces]
    tri_z = sz[faces].mean(axis=1)

    face_rgba = rgba_float[faces].mean(axis=1)
    face_r = face_rgba[:, 0]
    face_b = face_rgba[:, 2]
    face_a = face_rgba[:, 3]

    if mode == "wind_r":
        base_colors = _viridis_lut(face_r)
    elif mode == "ao_alpha":
        gray = np.clip(face_a * 255.0, 0.0, 255.0)
        base_colors = np.stack([gray, gray, gray], axis=1)
    else:
        palette = mesh.metadata.get("florashmora_palette") if isinstance(mesh.metadata, dict) else None
        bark_rgb = np.asarray(palette["bark"], dtype=np.float64) if (palette and "bark" in palette) else MAT_BARK_RGB
        leaf_rgb = np.asarray(palette["foliage"], dtype=np.float64) if (palette and "foliage" in palette) else MAT_LEAF_RGB
        bloom_rgb = np.asarray(palette["bloom"], dtype=np.float64) if (palette and "bloom" in palette) else MAT_BLOOM_RGB

        if palette and "foliage_tip" in palette:
            tip_rgb = np.asarray(palette["foliage_tip"], dtype=np.float64)
            z_lo = float(mesh.bounds[0, 2])
            z_hi = max(z_lo + 1e-4, float(mesh.bounds[1, 2]))
            face_z_norm = np.clip((mesh.vertices[:, 2][faces].mean(axis=1) - z_lo) / (z_hi - z_lo), 0.0, 1.0)
            tip_t = np.clip(0.55 * face_z_norm + 0.45 * face_a, 0.0, 1.0)
            leaf_col = (1.0 - tip_t[:, None]) * leaf_rgb[None, :] + tip_t[:, None] * tip_rgb[None, :]
        else:
            leaf_col = np.broadcast_to(leaf_rgb[None, :], (len(face_b), 3))

        base_colors = np.where(
            (face_b < 0.25)[:, None],
            bark_rgb[None, :],
            np.where((face_b < 0.75)[:, None], leaf_col, bloom_rgb[None, :]),
        )
        base_colors = base_colors * (0.35 + 0.65 * face_a[:, None])

    order = np.argsort(tri_z)

    light_key = np.array([0.42, 0.68, 0.60])
    light_key /= np.linalg.norm(light_key)
    light_fill = np.array([-0.55, -0.20, 0.81])
    light_fill /= np.linalg.norm(light_fill)

    if mode == "stylized":
        z0_cam = (np.array([[0.0, 0.0, 0.0]]) - center) @ rot.T
        gy = -(z0_cam[0, 1] - mid_xy[1]) * scale + (h * 0.5)
        if 10 <= gy <= h - 10:
            draw.line([(12, gy), (w - 12, gy)], fill=(45, 72, 62), width=1)

    for idx in order:
        if geom_normals_cam[idx][2] < -0.22:
            continue
        n = shade_normals_cam[idx]

        if mode in ("wind_r", "ao_alpha"):
            ndotl = max(0.0, float(np.dot(n, light_key)))
            shade = 0.78 + 0.22 * ndotl
        else:
            ndotl1 = max(0.0, float(np.dot(n, light_key)))
            ndotl2 = max(0.0, float(np.dot(n, light_fill)))
            shade = 0.34 + 0.52 * ndotl1 + 0.14 * ndotl2

        col = base_colors[idx] * shade
        r = min(255, int(col[0]))
        g = min(255, int(col[1]))
        b = min(255, int(col[2]))

        pts = [
            (float(tri_x[idx, 0]), float(tri_y[idx, 0])),
            (float(tri_x[idx, 1]), float(tri_y[idx, 1])),
            (float(tri_x[idx, 2]), float(tri_y[idx, 2])),
        ]
        edge_rgb = (max(0, r - 16), max(0, g - 16), max(0, b - 16))
        draw.polygon(pts, fill=(r, g, b), outline=edge_rgb)

    return img


def _render_flora_slice(
    mesh: trimesh.Trimesh,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
    axis_u: int,
    axis_v: int,
    size: Tuple[int, int],
    label: str,
    ui_font,
) -> Image.Image:
    w, h = size
    img = Image.new("RGB", (w, h), BG_VIEW)
    draw = ImageDraw.Draw(img)

    if len(mesh.faces) == 0:
        return img

    b_min, b_max = mesh.bounds
    u_min, u_max = float(b_min[axis_u]), float(b_max[axis_u])
    v_min, v_max = min(0.0, float(b_min[axis_v])), float(b_max[axis_v])
    span_u = max(0.4, u_max - u_min)
    span_v = max(0.4, v_max - v_min)

    pad = 24.0
    scale = min((w - 2 * pad) / span_u, (h - 2 * pad - 14) / span_v)
    mid_u = 0.5 * (u_min + u_max)
    mid_v = 0.5 * (v_min + v_max)

    def to_px(u: float, v: float) -> Tuple[float, float]:
        px = (u - mid_u) * scale + w * 0.5
        py = -(v - mid_v) * scale + (h * 0.5 + 6)
        return (px, py)

    raw_step = max(span_u, span_v) / 8.0
    grid_step = 0.25
    for candidate in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        if candidate >= raw_step:
            grid_step = candidate
            break

    cur_u = math.floor((u_min - grid_step) / grid_step) * grid_step
    while cur_u <= u_max + grid_step:
        px, _ = to_px(cur_u, mid_v)
        if 2 <= px <= w - 2:
            col = GRID_MAJOR if abs(cur_u) < 1e-4 else GRID_MINOR
            draw.line([(px, 20), (px, h - 4)], fill=col, width=1)
        cur_u += grid_step

    cur_v = math.floor((v_min - grid_step) / grid_step) * grid_step
    while cur_v <= v_max + grid_step:
        _, py = to_px(mid_u, cur_v)
        if 20 <= py <= h - 4:
            col = COL_PASS if abs(cur_v) < 1e-4 else GRID_MINOR
            draw.line([(4, py), (w - 4, py)], fill=col, width=2 if abs(cur_v) < 1e-4 else 1)
        cur_v += grid_step

    try:
        lines_3d = trimesh.intersections.mesh_plane(
            mesh=mesh,
            plane_normal=plane_normal,
            plane_origin=plane_origin,
        )
    except Exception:
        lines_3d = np.zeros((0, 2, 3))

    for seg in lines_3d:
        p0 = to_px(float(seg[0, axis_u]), float(seg[0, axis_v]))
        p1 = to_px(float(seg[1, axis_u]), float(seg[1, axis_v]))
        draw.line([p0, p1], fill=COL_SLICE_EDGE, width=2)

    draw.text((8, 5), f"{label}  (grid = {grid_step:g} m, Mint = Z=0)", fill=TEXT_MUTED, font=ui_font)
    return img


def _draw_panel_header(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, title: str, subtitle: str, ui_font) -> None:
    draw.text((x + 16, y + 12), title, fill=TEXT_PRIMARY, font=ui_font)
    draw.text((x + 16, y + 32), subtitle, fill=TEXT_MUTED, font=ui_font)
    draw.line([(x, y + 54), (x + w, y + 54)], fill=BORDER_COL, width=1)


def build_flora_diagnostic_sheet(
    mesh_path: Path,
    out_path: Path,
    budget_limit: int = 800,
    width: int = 1600,
    height: int = 1040,
) -> Tuple[Path, FloraAuditReport]:
    mesh = _extract_merged_mesh(mesh_path)
    report = audit_flora(mesh, filename=mesh_path.name, budget_limit=budget_limit)
    ui_font = ImageFont.load_default()

    canvas = Image.new("RGB", (width, height), BG_MAIN)
    draw = ImageDraw.Draw(canvas)

    within_budget = report.triangle_count <= report.budget_limit
    status_tag = "BUDGET PASS" if within_budget else "OVER BUDGET"

    header_h = 56
    draw.rectangle([0, 0, width, header_h], fill=(13, 15, 19))
    draw.line([(0, header_h), (width, header_h)], fill=BORDER_COL, width=1)

    banner = (
        f"FLORASHMORA DIAGNOSTIC  |  {mesh_path.name}  |  [{status_tag}: {report.triangle_count}/{report.budget_limit} tris]  |  "
        f"{report.extents[0]:.2f} x {report.extents[1]:.2f} x {report.extents[2]:.2f} m"
    )
    draw.text((20, 21), banner, fill=COL_PASS if within_budget else COL_FAIL, font=ui_font)

    margin = 16
    gutter = 16
    usable_w = width - 2 * margin - gutter
    usable_h = height - header_h - 2 * margin - gutter

    left_w = int(usable_w * 0.54)
    right_w = usable_w - left_w
    top_h = int(usable_h * 0.54)
    bot_h = usable_h - top_h

    # PANEL 1: Multi-Angle Stylized Shaded Views
    x0, y0 = margin, header_h + margin
    draw.rounded_rectangle([x0, y0, x0 + left_w, y0 + top_h], radius=8, fill=BG_CARD, outline=BORDER_COL, width=1)
    _draw_panel_header(
        draw, x0, y0, left_w,
        "1. MULTI-ANGLE SILHOUETTE & AO VIEWS",
        "Sub-part IDs (Blue channel) * Baked AO (Alpha) | Isometric, Front, and Top",
        ui_font,
    )

    inner_y = y0 + 64
    inner_h = top_h - 76
    iso_w = int((left_w - 44) * 0.56)
    side_w = (left_w - 44) - iso_w
    half_h = (inner_h - 10) // 2

    iso_img = render_flora_view(mesh, report.vertex_rgba_float, (iso_w, inner_h), yaw_deg=-36.0, pitch_deg=22.0, mode="stylized")
    front_img = render_flora_view(mesh, report.vertex_rgba_float, (side_w, half_h), yaw_deg=0.0, pitch_deg=0.0, mode="stylized")
    top_img = render_flora_view(mesh, report.vertex_rgba_float, (side_w, half_h), yaw_deg=0.0, pitch_deg=89.9, mode="stylized")

    canvas.paste(iso_img, (x0 + 16, inner_y))
    draw.rectangle([x0 + 16, inner_y, x0 + 16 + iso_w, inner_y + inner_h], outline=BORDER_COL)
    draw.text((x0 + 24, inner_y + 6), "ISOMETRIC (3/4)", fill=TEXT_MUTED, font=ui_font)

    sx_pos = x0 + 16 + iso_w + 12
    canvas.paste(front_img, (sx_pos, inner_y))
    draw.rectangle([sx_pos, inner_y, sx_pos + side_w, inner_y + half_h], outline=BORDER_COL)
    draw.text((sx_pos + 8, inner_y + 6), "FRONT (X-Z)", fill=TEXT_MUTED, font=ui_font)

    canvas.paste(top_img, (sx_pos, inner_y + half_h + 10))
    draw.rectangle([sx_pos, inner_y + half_h + 10, sx_pos + side_w, inner_y + inner_h], outline=BORDER_COL)
    draw.text((sx_pos + 8, inner_y + half_h + 16), "TOP CANOPY (X-Y)", fill=TEXT_MUTED, font=ui_font)

    # PANEL 2: False-Color Vertex Attribute Heatmaps
    x1, y1 = margin + left_w + gutter, header_h + margin
    draw.rounded_rectangle([x1, y1, x1 + right_w, y1 + top_h], radius=8, fill=BG_CARD, outline=BORDER_COL, width=1)
    _draw_panel_header(
        draw, x1, y1, right_w,
        "2. VERTEX ATTRIBUTE HEATMAPS (WIND R & AO ALPHA)",
        "Left: Wind Sway R (Indigo=0.0 Root -> Yellow=1.0 Tip) | Right: Baked AO Alpha",
        ui_font,
    )

    hm_w = (right_w - 44) // 2
    hm_h = top_h - 76
    wind_img = render_flora_view(mesh, report.vertex_rgba_float, (hm_w, hm_h), yaw_deg=-36.0, pitch_deg=22.0, mode="wind_r")
    ao_img = render_flora_view(mesh, report.vertex_rgba_float, (hm_w, hm_h), yaw_deg=-36.0, pitch_deg=22.0, mode="ao_alpha")

    canvas.paste(wind_img, (x1 + 16, y1 + 64))
    draw.rectangle([x1 + 16, y1 + 64, x1 + 16 + hm_w, y1 + 64 + hm_h], outline=BORDER_COL)
    draw.text((x1 + 24, y1 + 70), "RED CHANNEL: WIND SWAY", fill=TEXT_PRIMARY, font=ui_font)

    canvas.paste(ao_img, (x1 + 16 + hm_w + 12, y1 + 64))
    draw.rectangle([x1 + 16 + hm_w + 12, y1 + 64, x1 + 16 + 2 * hm_w + 12, y1 + 64 + hm_h], outline=BORDER_COL)
    draw.text((x1 + 24 + hm_w + 12, y1 + 70), "ALPHA CHANNEL: BAKED AO", fill=TEXT_PRIMARY, font=ui_font)

    # PANEL 3: Ground-Anchor & Canopy Spread Cross-Sections
    x2, y2 = margin, header_h + margin + top_h + gutter
    draw.rounded_rectangle([x2, y2, x2 + left_w, y2 + bot_h], radius=8, fill=BG_CARD, outline=BORDER_COL, width=1)
    _draw_panel_header(
        draw, x2, y2, left_w,
        "3. GROUND-ANCHOR & CANOPY SPREAD SLICES",
        "Verifies trunk/root grounding at Z=0 and radial crown profile",
        ui_font,
    )

    mid = np.array([
        0.5 * (report.bounds_min[0] + report.bounds_max[0]),
        0.5 * (report.bounds_min[1] + report.bounds_max[1]),
        0.5 * (report.bounds_min[2] + report.bounds_max[2]),
    ])
    sl_w = (left_w - 44) // 2
    sl_h = bot_h - 76

    slice_xz = _render_flora_slice(
        mesh, plane_origin=mid, plane_normal=np.array([0.0, 1.0, 0.0]),
        axis_u=0, axis_v=2, size=(sl_w, sl_h), label="X-Z TRUNK/CROWN SLICE", ui_font=ui_font
    )
    slice_yz = _render_flora_slice(
        mesh, plane_origin=mid, plane_normal=np.array([1.0, 0.0, 0.0]),
        axis_u=1, axis_v=2, size=(sl_w, sl_h), label="Y-Z TRUNK/CROWN SLICE", ui_font=ui_font
    )

    canvas.paste(slice_xz, (x2 + 16, y2 + 64))
    draw.rectangle([x2 + 16, y2 + 64, x2 + 16 + sl_w, y2 + 64 + sl_h], outline=BORDER_COL)

    canvas.paste(slice_yz, (x2 + 16 + sl_w + 12, y2 + 64))
    draw.rectangle([x2 + 16 + sl_w + 12, y2 + 64, x2 + 16 + 2 * sl_w + 12, y2 + 64 + sl_h], outline=BORDER_COL)

    # PANEL 4: Triangle-Budget & Vertex Channel Scorecard
    x3, y3 = margin + left_w + gutter, header_h + margin + top_h + gutter
    draw.rounded_rectangle([x3, y3, x3 + right_w, y3 + bot_h], radius=8, fill=BG_CARD, outline=BORDER_COL, width=1)
    _draw_panel_header(
        draw, x3, y3, right_w,
        "4. TRIANGLE BUDGET & VERTEX CHANNEL AUDIT",
        "Checks poly budget, sub-part split, root wind pinning & AO range",
        ui_font,
    )

    budget_pct = (report.triangle_count / max(1, report.budget_limit)) * 100.0
    budget_col = COL_PASS if budget_pct <= 90.0 else (COL_WARN if budget_pct <= 100.0 else COL_FAIL)

    pin_ok = report.ground_wind_max <= 0.06
    ao_range = report.ao_max - report.ao_min
    ao_ok = ao_range >= 0.20

    norm_label = (
        f"Custom NORMAL (mean Nz = {report.foliage_normal_nz_mean:+.2f})"
        if report.has_custom_normals
        else "Geometric (no NORMAL attr)"
    )

    rows: List[Tuple[str, str, Tuple[int, int, int]]] = [
        ("Triangle Budget:", f"{report.triangle_count:,} / {report.budget_limit:,} tris  ({budget_pct:.1f}%)", budget_col),
        ("Sub-Part Split (B-ID):", f"Wood: {report.wood_triangles} | Leaf: {report.foliage_triangles} | Bloom: {report.blossom_triangles}", TEXT_PRIMARY),
        ("Dimensions (X x Y x Z):", f"{report.extents[0]:.2f} x {report.extents[1]:.2f} x {report.extents[2]:.2f} m  (Verts: {report.vertex_count:,})", TEXT_PRIMARY),
        ("Root / Ground Z-Range:", f"min Z = {report.bounds_min[2]:+.3f} m  ->  max Z = {report.bounds_max[2]:+.3f} m", COL_PASS if report.bounds_min[2] <= 0.02 else COL_FAIL),
        ("Ground Wind Pinning (R):", f"max R near Z=0: {report.ground_wind_max:.3f}  ({'PINNED' if pin_ok else 'SLIDING ROOT!'})", COL_PASS if pin_ok else COL_FAIL),
        ("Wind / Flutter Range:", f"R: [{report.wind_min:.2f}, {report.wind_max:.2f}]   G flutter max: {report.flutter_max:.2f}", TEXT_PRIMARY),
        ("Baked AO Range (Alpha):", f"[{report.ao_min:.2f}, {report.ao_max:.2f}]  (contrast = {ao_range:.2f})", COL_PASS if ao_ok else COL_WARN),
        ("Foliage Normals:", norm_label, COL_PASS if report.has_custom_normals else TEXT_MUTED),
    ]

    ry = y3 + 68
    row_h = max(26, (bot_h - 82) // len(rows))
    for label, val, col in rows:
        draw.rectangle([x3 + 16, ry, x3 + right_w - 16, ry + row_h - 4], fill=BG_VIEW, outline=BORDER_COL, width=1)
        draw.text((x3 + 26, ry + (row_h - 16) // 2), label, fill=TEXT_MUTED, font=ui_font)
        draw.text((x3 + 215, ry + (row_h - 16) // 2), val, fill=col, font=ui_font)
        ry += row_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="PNG")
    return out_path, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect botanical GLB/PLY asset and render 4-panel diagnostic PNG.")
    parser.add_argument("mesh_file", type=Path, help="Path to .glb or .ply botanical mesh")
    parser.add_argument("--out", type=Path, default=Path("flora_preview.png"), help="Output diagnostic PNG path")
    parser.add_argument("--budget", type=int, default=800, help="Target triangle budget (default: 800)")
    parser.add_argument("--width", type=int, default=1600, help="Sheet width in pixels")
    parser.add_argument("--height", type=int, default=1040, help="Sheet height in pixels")
    args = parser.parse_args()

    saved, rep = build_flora_diagnostic_sheet(
        args.mesh_file,
        args.out,
        budget_limit=args.budget,
        width=args.width,
        height=args.height,
    )
    print(f"Saved botanical diagnostic sheet to {saved}")
    print(
        f"Summary: tris={rep.triangle_count}/{rep.budget_limit}, "
        f"ground_wind_max={rep.ground_wind_max:.3f}, "
        f"ao=[{rep.ao_min:.2f}, {rep.ao_max:.2f}]"
    )


if __name__ == "__main__":
    main()
