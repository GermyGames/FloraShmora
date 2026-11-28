# FloraShmora

Procedural botanical generator (`.glb` / `.ply`) with spline-welded branching, 3D foliage sprays, projected normals, baked wind/AO vertex colors, and closed-loop 4-panel visual diagnostics for AI coding agents and game developers.

**FloraShmora** replaces heavy photogrammetry scans and alpha-card overdraw with deterministic L-systems, 3D space colonization, golden-angle phyllotaxis, and multi-order botanical skeletons—packing structural wind sway, leaf flutter, sub-part material IDs, and volumetric sky-ray ambient occlusion directly into `COLOR_0` vertex attributes alongside stylized projected normals and optional glTF color palettes.

---

## Features

- **Botanical Generation Engines (`scripts/flora_builder.py`):**
  - `generate_space_colonization()` — 3D Runions attractor-cloud tree and root-flare generator with pipe-model branch radius accumulation.
  - `generate_lsystem_skeleton()` — Deterministic 3D turtle L-system with tropism bending and step decay.
  - `phyllotaxis_points()` — Golden-angle (`137.508°`) spiral generator for ferns, rosettes, succulents, and blossom heads.
  - `FloraMeshBuilder` — Sweeps spline-welded parallel-transport branch tubes with fluted bark (`add_welded_skeleton_branches()`), golden-angle phyllotactic 3D leaf sprays (`add_leaf_spray()`), herringbone conifer needle boughs (`add_conifer_bough_spray()`), radial blossoms & berries (`add_blossom_rosette()`, `add_berry_cluster()`), embedded `florashmora_palette` color metadata (`set_palette()`), stylized proxy-volume projected foliage normals (`project_foliage_normals(mode="ellipsoid" | "lobe" | "cone" | "hemisphere")`), low-poly tapered tubes, faceted foliage clusters, double-sided arched blades, volumetric 3D sky-ray AO, and binary glTF 2.0 (`.glb`) / `.ply` export.
- **4-Panel Visual & Budget Inspector (`scripts/inspect_flora.py`):**
  1. **Multi-Angle Silhouette & AO Views:** Isometric, Front (`X-Z`), and Top (`X-Y`) renders shaded by exported vertex normals, sub-part ID (`B`), optional embedded `florashmora_palette`, and baked AO (`A`) with zero OpenGL/X11 dependencies.
  2. **Vertex Attribute Heatmaps:** Side-by-side false-color views of Red (`R` wind sway) and Alpha (`A` baked ambient occlusion).
  3. **Ground-Anchor & Canopy Spread Slices:** `X-Z` and `Y-Z` mid-plane cuts over a calibrated meter grid highlighting `Z = 0` ground contact.
  4. **Triangle Budget & Channel Scorecard:** Audits polygon count against target budget, wood/leaf/blossom split, ground-contact wind pinning, AO contrast range, and exported `Foliage Normals` status.

---

## Examples

### Grand Old Oak (`examples/grand_old_oak.py`)

Centuries-old open-grown broadleaf hero tree built with a 4-order welded skeleton (fluted trunk, 7 sinuous forked buttress roots emerging smoothly from the bottom of the root flare along `Z ≈ 0`, 6 spreading scaffold boughs + central crown leader, curved secondary limbs, and space-colonized tertiary twigs), `2,462` individual V-folded 3D oak leaves, lobe-projected stylized normals, and volumetric 3D sky-ray AO.

![Grand Old Oak 4-Panel Diagnostic](docs/images/grand_old_oak_preview.png)

- **Metrics:** `14,028 tris` (`Wood: 4,180 | Leaf: 9,848`), `11.56 × 11.01 × 10.01 m`, `min Z = -0.249 m`, `ground_wind_max = 0.000` (`PINNED`), `AO = [0.29, 0.99]`, `Custom NORMAL (mean Nz = +0.26)`
- **Output:** `output/GrandOldOak/` (`GrandOldOak.glb`, `GrandOldOak_preview.png`)
- **Run:** `python florashmora.py run examples/grand_old_oak.py --budget 16000`

---

### Spruce Forest Set (`examples/spruce_forest_set.py`)

Three distinct conifer archetypes built from a parameterized excurrent trunk, synced lower root flare, golden-angle J-curved bough whorls, lateral branchlets, herringbone 3D conifer needle sprays (`add_conifer_bough_spray()`), and conical projected normals (`mode="cone"`).

![Spruce Forest Set](docs/images/spruce_forest_set.png)

| Asset | Dimensions (`X × Y × Z`) | Triangles | Projected Normals | Botanical Character |
| :--- | :--- | :--- | :--- | :--- |
| **`YoungSpruce`** | `4.72 × 4.86 × 9.05 m` | `10,778` (`Wood: 3,950 \| Leaf: 6,828`) | `cone` (`mean Nz = +0.54`) | Vigorous low evergreen skirt, ascending spire boughs, zero deadwood |
| **`NorwaySpruce`** | `6.85 × 6.50 × 14.10 m` | `14,098` (`Wood: 5,266 \| Leaf: 8,832`) | `cone` (`mean Nz = +0.52`) | Towering forest spruce with J-curved drooping curtains, 2 deadwood stubs, 6 forked roots |
| **`OldGrowthSpruce`** | `6.87 × 6.86 × 16.09 m` | `14,141` (`Wood: 5,141 \| Leaf: 9,000`) | `cone` (`mean Nz = +0.52`) | Rugged subalpine giant with wind-swayed bole, 4 gnarly lower deadwood stubs, snow-weighted tiers |

- **Output:** `output/YoungSpruce/`, `output/NorwaySpruce/`, `output/OldGrowthSpruce/`
- **Run:** `python florashmora.py run examples/spruce_forest_set.py --budget 16000`

---

### Stylized Bush Set (`examples/bush_set.py`)

Three varied shrub archetypes pairing distinct branching habits and normal projection modes with custom per-asset color palettes embedded in glTF metadata (`set_palette()`).

![Stylized Bush Set](docs/images/bush_set.png)

| Asset | Dimensions (`X × Y × Z`) | Triangles | Color Palette | Habit & Normal Projection |
| :--- | :--- | :--- | :--- | :--- |
| **`AzaleaBlossomBush`** | `2.36 × 2.38 × 1.56 m` | `4,307` (`Wood: 783 \| Leaf: 2,264 \| Bloom: 1,260`) | Espresso bark, emerald-to-jade leaves, coral-rose blossoms | Rounded garden flowering dome (`add_blossom_rosette`), `mode="lobe"` (`mean Nz = +0.57`) |
| **`AutumnBurningBush`** | `2.74 × 2.75 × 2.12 m` | `3,637` (`Wood: 857 \| Leaf: 1,136 \| Bloom: 1,644`) | Walnut bark, burgundy-to-scarlet leaves, golden-amber tips | Airy upright open-vase fountain shrub, `mode="ellipsoid"` (`mean Nz = +0.39`) |
| **`AlpineJuniperBush`** | `2.16 × 2.05 × 0.96 m` | `3,630` (`Wood: 594 \| Leaf: 2,436 \| Bloom: 600`) | Reddish-cedar bark, teal-to-seafoam needles, blue berries | Low sprawling windswept alpine mat (`add_berry_cluster`), `mode="hemisphere"` (`mean Nz = +0.73`) |

- **Output:** `output/AzaleaBlossomBush/`, `output/AutumnBurningBush/`, `output/AlpineJuniperBush/`
- **Run:** `python florashmora.py run examples/bush_set.py --budget 6000`

---

### Low-Poly & Phyllotaxis Examples

- **Low-Poly Stylized Oak (`examples/stylized_oak.py`):** Minimalist space-colonization oak with flared surface roots and faceted icosphere foliage clusters (`python florashmora.py run examples/stylized_oak.py --budget 800`).
- **Phyllotaxis Fern & L-System Shrub (`examples/phyllotaxis_fern.py`):** Golden-angle (`137.508°`) arched fern rosette and L-system flowering shrub (`python florashmora.py run examples/phyllotaxis_fern.py --budget 450`).

---

## Python API Example

Create a custom flowering shrub with spline-welded stems, 3D leaf sprays, radial blossoms, embedded palette metadata, and stylized projected normals:

```python
import math
from scripts.flora_builder import BranchSkeleton, FloraMeshBuilder

skel = BranchSkeleton()
n0 = skel.add_node((0.0, 0.0, -0.10), parent=None, radius=0.08, is_root=True)
n1 = skel.add_node((0.0, 0.0, 0.16), parent=n0, radius=0.06, is_root=False)

tips = []
for i in range(6):
    az = 2.0 * math.pi * i / 6.0
    dx, dy = math.cos(az), math.sin(az)
    mid = skel.add_node((0.28 * dx, 0.28 * dy, 0.52), parent=n1, radius=0.03)
    tip = skel.add_node((0.52 * dx, 0.52 * dy, 0.88), parent=mid, radius=0.015)
    tips.append(((0.52 * dx, 0.52 * dy, 0.88), (dx, dy, 0.75)))

skel.finalize_topology(tip_radius=0.015)

builder = FloraMeshBuilder()
builder.set_palette(bark=(92, 68, 54), foliage=(48, 128, 76), foliage_tip=(104, 184, 98), bloom=(244, 108, 152))
builder.add_welded_skeleton_branches(skel, min_radial_segments=4, max_radial_segments=7, pin_z_height=0.16)

for idx, (pos, tdir) in enumerate(tips):
    builder.add_leaf_spray(origin=pos, twig_dir=tdir, canopy_center=(0.0, 0.0, 0.55), leaf_count=14, seed=idx)
    builder.add_blossom_rosette(center=(pos[0], pos[1], pos[2] + 0.08), normal_dir=(0.0, 0.0, 1.0), seed=idx)

builder.project_foliage_normals(mode="hemisphere", blend=0.88, up_bias=0.32)
builder.export_glb("output/CustomShrub/CustomShrub.glb", ao_strength=0.82)
```

---

## Installation

Requires Python 3.10+:

```bash
git clone https://github.com/GermyGames/FloraShmora.git
cd FloraShmora
pip install numpy trimesh pillow
```

*(On PEP 668 externally managed Python installations, create a virtual environment via `python3 -m venv --system-site-packages .venv` and install `trimesh` inside it.)*

---

## Quickstart

Run the built-in smoke test (generates a space-colonization tree in `dist/` and renders its 4-panel diagnostic PNG):

```bash
python florashmora.py smoke
```

Inspect any standalone `.glb` or `.ply` asset directly:

```bash
python florashmora.py inspect path/to/tree.glb --budget 16000 --out preview.png
```

---

## Vertex Color Shader Contract (`COLOR_0` RGBA)

| Channel | Range | Meaning in Shader |
| :--- | :--- | :--- |
| **Red (`R`)** | `0.0 – 1.0` | Primary trunk/branch wind-sway phase weight (`0.0` pinned at `Z <= 0`) |
| **Green (`G`)** | `0.0 – 1.0` | High-frequency leaf/petal flutter weight (`0.0` on wood/bark) |
| **Blue (`B`)** | `0.0 / 0.5 / 1.0` | Material sub-part ID (`0.0` = bark, `0.5` = foliage, `1.0` = blossom/berry/tip-flush) |
| **Alpha (`A`)** | `0.22 – 1.0` | Baked volumetric sky-ray Ambient Occlusion (`1.0` = full sky exposure) |

---

## Repository Structure

```text
FloraShmora/
├── SKILL.md                        # Agent botanical rules, channel contract & refinement loop
├── florashmora.py                  # Unified CLI entry point (run / inspect / smoke)
├── docs/
│   └── images/                     # Showcase galleries & diagnostic renders for README.md
├── output/                         # Generated per-item .glb meshes and 4-panel diagnostic previews
│   ├── GrandOldOak/
│   ├── YoungSpruce/
│   ├── NorwaySpruce/
│   ├── OldGrowthSpruce/
│   ├── AzaleaBlossomBush/
│   ├── AutumnBurningBush/
│   └── AlpineJuniperBush/
├── scripts/
│   ├── flora_builder.py            # L-systems, space colonization, welded tubes, sprays & GLB/PLY baker
│   └── inspect_flora.py            # 4-panel software rasterizer & triangle-budget auditor
└── examples/
    ├── grand_old_oak.py            # Multi-order ancient oak with spline-welded bark & 3D leaf sprays
    ├── spruce_forest_set.py        # 3-tree spruce set (Young, Norway, Old-Growth) with conifer needle sprays
    ├── bush_set.py                 # 3-style flowering/autumn/conifer bush set with embedded color palettes
    ├── stylized_oak.py             # Low-poly space-colonization oak tree with flared roots
    └── phyllotaxis_fern.py         # Golden-angle fern rosette & L-system flowering shrub
```
