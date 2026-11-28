---
name: FloraShmora
description: Procedural botanical generator (multi-order spline-welded branching, L-systems, space colonization, phyllotaxis leaf sprays) with volumetric 3D sky-ray AO, baked wind vertex colors, and closed-loop 4-panel visual inspection.
---

# FloraShmora

Generate game-ready botanical trees, shrubs, ferns, flowers, and root networks (`.glb` / `.ply`) through deterministic Python algorithms and a closed-loop 4-panel visual diagnostic workflow—supporting both high-craft multi-order spline-welded trees with individual phyllotactic 3D leaf sprays and ultra-low-poly stylized LOD assets without photogrammetry scans or alpha-card overdraw.

## Prerequisites

- Python 3.10+
- `numpy`, `trimesh`, and `pillow` (`pip install numpy trimesh pillow`)
- On PEP 668 externally managed Python installations (`EXTERNALLY-MANAGED`), create an isolated virtual environment (e.g., `python3 -m venv --system-site-packages /path/to/venv`) and run `pip install trimesh` inside it.

## Repository Layout

- `florashmora.py` — Unified CLI entry point (`run`, `inspect`, `smoke`).
- `scripts/flora_builder.py` — Botanical generation engines (`generate_lsystem_skeleton`, `generate_space_colonization`, `phyllotaxis_points`, `FloraMeshBuilder` with `add_welded_skeleton_branches`, `add_leaf_spray`, `add_conifer_bough_spray`, `add_blossom_rosette`, `add_berry_cluster`, `set_palette`, `project_foliage_normals`, `add_skeleton_branches`, `add_foliage_cluster`, `add_blade_frond`, volumetric 3D voxel sky-ray AO, baked RGBA vertex colors, and `.glb` / `.ply` export).
- `scripts/inspect_flora.py` — Pure-NumPy 4-panel diagnostic PNG renderer (multi-angle silhouette/AO views shaded by exported normals and optional `florashmora_palette`, wind & AO false-color heatmaps, ground-anchor slices, and triangle-budget audit).
- `examples/grand_old_oak.py` — Multi-order ancient oak tree with spline-welded fluted bark, 7 sinuous forked buttress roots, Runions tertiary crown twigs, ~2,460+ V-folded phyllotactic 3D oak leaves, and volumetric AO.
- `examples/spruce_forest_set.py` — 3-tree conifer forest set (`YoungSpruce`, `NorwaySpruce`, `OldGrowthSpruce`) with golden-angle J-curved whorls, lower deadwood stubs, creeping roots, and herringbone 3D needle sprays (`add_conifer_bough_spray`).
- `examples/bush_set.py` — 3-style/3-palette shrub set (`AzaleaBlossomBush`, `AutumnBurningBush`, `AlpineJuniperBush`) demonstrating `add_blossom_rosette`, `add_berry_cluster`, `set_palette`, and stylized projected normals.
- `examples/stylized_oak.py` — Low-poly space-colonization oak tree with flared surface roots and bent-normal icosphere foliage clusters.
- `examples/phyllotaxis_fern.py` — Golden-angle (`137.508°`) phyllotaxis fern rosette and L-system flowering shrub.
- `output/` — Tracked per-item asset folders (`output/<ItemName>/<ItemName>.glb` + `<ItemName>_preview.png`).

---

## Core Workflow (Closed-Loop Refinement)

Follow this exact 5-step loop for every botanical asset:

### 1. Define Tiered Triangle Budget, Grounding & Slice Centering (`+Z` Up, Rooted at `Z = 0`)
- Establish `max_triangles` before generating geometry:
  - **Hero Trees (Botanical / Multi-Order Leaf-Spray):** `8,000–15,500` triangles (stay `<= 16,000` so `scripts/inspect_flora.py` renders 100% of faces without subsampling; target `<= 90%` of `--budget 16000`, i.e., `<= 14,400`, for a green audit pass).
  - **Stylized Low-Poly Trees (Mobile / Distant LOD):** `450–1,800` triangles.
  - **Shrubs & Ferns:** `2,500–6,000` triangles for full-leaf/blossom/berry shrubs (`add_leaf_spray`, `add_blossom_rosette`, `add_berry_cluster`); `150–450` triangles for ultra-low-poly LOD.
  - **Grass Tufts & Flowers:** `40–300` triangles.
- Anchor the trunk base at `(0, 0, 0)` and extend surface roots and the subterranean trunk base slightly below `Z = 0` (`-0.05` to `-0.25 m`) so plants never float on sloped terrain.
- Export each created asset into its own per-item subfolder under `output/` (`output/<ItemName>/<ItemName>.glb`), so `florashmora.py run` writes `<ItemName>_preview.png` beside it and the item folder can be tracked in the repo.
- Keep the overall canopy X/Y bounds roughly centered over `(0, 0)` (within `~±0.35 m`) so Panel 3's bounding-box mid-plane slices (`X-Z` and `Y-Z`) cleanly bisect the trunk at `Z = 0`.

### 2. Botanical Architecture, Grounded Root Flare & Foliage Craft
- **Multi-Order Spline-Welded Branching (`add_welded_skeleton_branches`):**
  - Prefer `add_welded_skeleton_branches` (continuous chain decomposition, Catmull-Rom spline smoothing, twist-free parallel-transport Bishop rings, radius-adaptive `4–12+` radial segments, and organic `bark_roughness`) over disconnected segment frustums (`add_skeleton_branches`).
  - Build an authentic multi-order hierarchy tapered via Murray's-law pipe model (`finalize_topology`):
    - **Order 0:** Gnarled, fluted trunk anchored below `Z = 0`.
    - **Order 1:** Staggered spreading primary scaffold boughs **plus a steeper central crown-dome leader** (prevents top V-notches or hollow center peepholes in Front/Top views).
    - **Order 2:** Curved secondary limbs diverging outward/laterally without inward criss-crossing toward the trunk.
    - **Order 3:** Runions 3D space-colonized tertiary branches and fine twigs grown inside a **multi-lobed attractor cloud** (broad umbrella dome + sector sub-crown lobes) for natural sunlit negative space.
- **Root-to-Trunk Flare Continuity:**
  - Sync lower trunk `flute_angles` with surface root azimuths (`flute_strength ≈ 0.34–0.40`, `flute_height ≈ 1.6–1.8 m`).
  - Start buttress root origins **low inside the bottom of the trunk flare** (`z ≈ 0.01–0.05 m`), creeping half-buried along `Z ≈ 0` (`arch_z ≈ 0.00–0.03 m`, `snake_z ≈ -0.04` to `-0.01 m`) before plunging underground (`-0.12` to `-0.18 m`).
  - **Never** start roots high up on the trunk wall above the flare (`z >= 0.4 m`)—that creates spider-leg struts and under-root air gaps.
- **Twig-Anchored 3D Leaf & Conifer Sprays (`add_leaf_spray` / `add_conifer_bough_spray`) vs. Blobs:**
  - For proper broadleaf trees, use `add_leaf_spray` (golden-angle `137.508°` phyllotactic sprays of double-sided V-folded 3D leaves) anchored directly onto terminal and sub-terminal twigs.
  - For conifers (spruce, fir, pine), use `add_conifer_bough_spray` along J-curved tiered whorl segments and lateral branchlets (generating herringbone V-folded shoots, upper sun-catching ridges, hanging needle curtains, and terminal tufts).
  - Scale individual shoots/blades proportionally to crown width (`~3.5–5%`) and dress upper/outer `is_tip` twigs or spire whorls **top-down first** so a triangle cap never starves the crown silhouette or apex.
  - Reserve `add_foliage_cluster` (icospheres) strictly for ultra-low-poly or distant LOD assets.
- **Stylized Projected Foliage Normals (`project_foliage_normals`):**
  - Before exporting, call `builder.project_foliage_normals(mode=..., blend=0.88–0.92, up_bias=0.22–0.28)` to project smooth proxy normals exclusively onto foliage vertices (`B >= 0.25`) while keeping bark normals untouched:
    - `"ellipsoid"` / `"lobe"`: Smooth painterly shading across broadleaf crowns (`"lobe"` blends global ellipsoid normals with soft local `lobe_centers` or `_spray_centers`).
    - `"cone"`: Tapered radial-upward projection for spruce/conifer spires (avoids overly dark downward bottom normals).
    - `"hemisphere"`: Dome projection for low shrubs and bushes.
  - `scripts/inspect_flora.py` automatically preserves exported `.glb` `vertex_normals`, culls backfaces with geometric `face_normals`, and shades Panel 1 using those custom normals so stylized light wrap can be verified directly in `*_preview.png`.

### 3. Pack Shader-Ready Vertex Colors (`COLOR_0` RGBA) & Tall-Tree Pinning
Every exported mesh bakes four deterministic channels into per-vertex RGBA:
- **Red (`R`):** Primary structural wind-sway weight (`0.0` pinned at ground contact → `1.0` at crown tips).
  - **Tall-Tree Pinning Rule:** `inspect_flora.py` audits `z <= max(0.04, b_min[2] + 0.04 * extents[2])`, which rises to `~0.18–0.20 m` on a `10 m` tall tree. Always set `pin_z_height >= max(0.25, 0.03 * height)` on aerial wood and `is_root=True` on all root chains and the subterranean trunk base node (`z < 0`) so `ground_wind_max == 0.000`.
- **Green (`G`):** Secondary leaf/blade edge flutter weight (`0.0` on rigid wood/bark, `0.15–1.0` across leaves and petals).
- **Blue (`B`):** Material sub-part ID (`0.0` = bark/stem, `0.5` = foliage/fronds, `1.0` = blossoms/fruit) so a single shader material can tint every sub-part cleanly. Call `builder.set_palette(bark=..., foliage=..., foliage_tip=..., bloom=...)` to embed per-asset RGB color palettes into glTF metadata (`florashmora_palette`) for previewing and engine import without altering `COLOR_0`.
- **Alpha (`A`):** Baked Ambient Occlusion (`0.22–0.45` inside dense canopy cores and undersides, `0.90–1.0` at outer crown tips; target `ao_strength ≈ 0.80–0.88`, `contrast >= 0.50`). When `add_leaf_spray`, `add_conifer_bough_spray`, `add_blossom_rosette`, or `add_berry_cluster` populates `_foliage_points`, `bake_and_build_mesh` automatically computes volumetric 3D voxel sky-ray transmittance across branches and leaves; `add_foliage_cluster` uses legacy spherical centroid occlusion.

### 4. Compile & Render Visual Diagnostics
Execute your generator script and render the 4-panel diagnostic sheet alongside the mesh in `output/<ItemName>/`:

```bash
# Botanical hero tree (multi-order welded wood + 3D leaf sprays) -> output/GrandOldOak/
python florashmora.py run examples/grand_old_oak.py --budget 16000

# Stylized low-poly plant/tree -> output/<ItemName>/
python florashmora.py run my_plant.py --budget 800
```

### 5. Inspect `*_preview.png` & Tune Parameters
Examine all four panels of the diagnostic PNG before finalizing the `.glb`:

1. **Panel 1 (Multi-Angle Silhouette & AO Views):**
   - Check Isometric, Front (`X-Z`), and Top (`X-Y`) silhouettes: no smooshed geometric blobs (unless targeting ultra-low-poly LOD), no central crown V-notch or top peephole, roots emerging seamlessly from the **bottom** of the fluted trunk flare along `Z ≈ 0`, outward-facing branch normals (no inside-out culling), readable multi-order forks, and natural negative space.
2. **Panel 2 (Vertex Attribute Heatmaps):**
   - **Left (`RED CHANNEL: WIND SWAY`):** Verify a smooth gradient from deep indigo (`0.0`) across all roots and the grounded trunk base up to yellow (`1.0`) at the outer/upper crown tips.
   - **Right (`ALPHA CHANNEL: BAKED AO`):** Confirm interior branches and lower canopy undersides show noticeably darker volumetric AO than sunlit outer crown surfaces.
3. **Panel 3 (Ground-Anchor & Canopy Spread Slices):**
   - Confirm both `X-Z` and `Y-Z` mid-plane slices cleanly bisect the flared trunk/roots across the **Mint Green (`Z = 0`)** ground line and display an arched, balanced overhead canopy profile.
4. **Panel 4 (Triangle Budget & Vertex Channel Audit):**
   - Confirm `Triangle Budget` is `<= 100%` (green `<= 90%`, and `<= 16,000` tris for un-subsampled rendering), `Root / Ground Z-Range` has `min Z` in `[-0.25, -0.05] m`, `Ground Wind Pinning (R)` reports `PINNED` (`max R near Z=0 <= 0.06`, ideally `0.000`), `Baked AO Range (Alpha)` shows strong contrast (`>= 0.20`, ideally `>= 0.50` on full-canopy trees), and `Foliage Normals` confirms `Custom NORMAL` with positive `mean Nz` when projected normals are used.
