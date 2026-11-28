# FloraShmora

Procedural low-poly botanical generator (`.glb` / `.ply`) with baked wind/AO vertex colors and closed-loop visual diagnostics for AI coding agents and game developers.

**FloraShmora** replaces heavy photogrammetry scans and alpha-card overdraw with deterministic L-systems, 3D space colonization, and golden-angle phyllotaxis spirals—packing structural wind sway, leaf flutter, sub-part material IDs, and ambient occlusion directly into `COLOR_0` vertex attributes.

---

## Features

- **Botanical Generation Engines (`scripts/flora_builder.py`):**
  - `generate_space_colonization()` — 3D Runions attractor-cloud tree and root-flare generator with pipe-model branch radius accumulation.
  - `generate_lsystem_skeleton()` — Deterministic 3D turtle L-system with tropism bending and step decay.
  - `phyllotaxis_points()` — Golden-angle (`137.508°`) spiral generator for ferns, rosettes, succulents, and blossom heads.
  - `FloraMeshBuilder` — Sweeps spline-welded parallel-transport branch tubes with fluted bark (`add_welded_skeleton_branches()`), golden-angle phyllotactic 3D leaf sprays (`add_leaf_spray()`), herringbone conifer needle boughs (`add_conifer_bough_spray()`), radial blossoms & berries (`add_blossom_rosette()`, `add_berry_cluster()`), embedded `florashmora_palette` color metadata (`set_palette()`), stylized proxy-volume projected foliage normals (`project_foliage_normals(mode="ellipsoid" | "lobe" | "cone" | "hemisphere")`), low-poly tapered tubes, faceted foliage clusters, double-sided arched blades, volumetric 3D sky-ray AO, and binary glTF 2.0 (`.glb`) / `.ply` export.
- **4-Panel Visual & Budget Inspector (`scripts/inspect_flora.py`):**
  1. **Multi-Angle Silhouette & AO Views:** Isometric, Front (`X-Z`), and Top (`X-Y`) renders shaded by exported vertex normals, sub-part ID (`B`), and baked AO (`A`) with zero OpenGL/X11 dependencies.
  2. **Vertex Attribute Heatmaps:** Side-by-side false-color views of Red (`R` wind sway) and Alpha (`A` baked ambient occlusion).
  3. **Ground-Anchor & Canopy Spread Slices:** `X-Z` and `Y-Z` mid-plane cuts over a calibrated meter grid highlighting `Z = 0` ground contact.
  4. **Triangle Budget & Channel Scorecard:** Audits polygon count against target budget, wood/leaf/blossom split, ground-contact wind pinning, AO contrast range, and exported `Foliage Normals` status.

---

## Installation

Requires Python 3.10+:

```bash
git clone https://github.com/GermyGames/FloraShmora.git
cd FloraShmora
pip install numpy trimesh pillow
```

---

## Quickstart

Run the built-in smoke test (generates a space-colonization tree in `dist/` and renders its 4-panel diagnostic PNG):

```bash
python florashmora.py smoke
```

Build and inspect the included botanical examples in a single command:

```bash
# Multi-order botanical grand old oak with fluted bark, forked roots & 3D leaf sprays (~14,000 tris)
python florashmora.py run examples/grand_old_oak.py --budget 16000

# 3-tree conifer forest set (YoungSpruce, NorwaySpruce, OldGrowthSpruce)
python florashmora.py run examples/spruce_forest_set.py --budget 16000

# 3-style botanical bush set (AzaleaBlossomBush, AutumnBurningBush, AlpineJuniperBush)
python florashmora.py run examples/bush_set.py --budget 6000

# Space-colonization low-poly stylized oak tree with flared roots
python florashmora.py run examples/stylized_oak.py --budget 800

# Golden-angle phyllotaxis fern rosette & L-system flowering shrub
python florashmora.py run examples/phyllotaxis_fern.py --budget 450
```

Inspect any standalone `.glb` or `.ply` asset directly:

```bash
python florashmora.py inspect path/to/tree.glb --budget 600 --out preview.png
```

---

## Vertex Color Shader Contract (`COLOR_0` RGBA)

| Channel | Range | Meaning in Shader |
| :--- | :--- | :--- |
| **Red (`R`)** | `0.0 – 1.0` | Primary trunk/branch wind-sway phase weight (`0.0` pinned at `Z <= 0`) |
| **Green (`G`)** | `0.0 – 1.0` | High-frequency leaf/petal flutter weight (`0.0` on wood/bark) |
| **Blue (`B`)** | `0.0 / 0.5 / 1.0` | Material sub-part ID (`0.0` = bark, `0.5` = foliage, `1.0` = blossom) |
| **Alpha (`A`)** | `0.22 – 1.0` | Baked approximate Ambient Occlusion (`1.0` = full sky exposure) |

---

## Repository Structure

```text
FloraShmora/
├── SKILL.md                    # Agent botanical rules, channel contract & refinement loop
├── florashmora.py              # Unified CLI entry point (run / inspect / smoke)
├── scripts/
│   ├── flora_builder.py        # L-systems, space colonization, phyllotaxis & GLB/PLY baker
│   └── inspect_flora.py        # 4-panel software rasterizer & triangle-budget auditor
└── examples/
    ├── grand_old_oak.py        # Multi-order ancient oak with spline-welded bark & 3D leaf sprays
    ├── spruce_forest_set.py    # 3-tree spruce set (Young, Norway, Old-Growth) with conifer needle sprays
    ├── bush_set.py             # 3-style flowering/autumn/conifer bush set with embedded color palettes
    ├── stylized_oak.py         # Low-poly space-colonization oak tree with flared roots
    └── phyllotaxis_fern.py     # Golden-angle fern rosette & L-system flowering shrub
```
