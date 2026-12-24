

<div align="center">

# Collada (DAE) for Blender 5

Collada (`.dae`) import and export for Blender 5.0 and later, ported from Blender 4.5.1, with BeamNG.drive `.cdae` support and vehicle import from the game's zips.

[![Build & Parity Tests](https://github.com/likeBloodMoon/blender5-collada/actions/workflows/build.yml/badge.svg)](https://github.com/likeBloodMoon/blender5-collada/actions/workflows/build.yml)
[![Latest release](https://img.shields.io/github/v/release/likeBloodMoon/blender5-collada?label=release&color=2ea44f)](https://github.com/likeBloodMoon/blender5-collada/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/likeBloodMoon/blender5-collada/total?color=informational)](https://github.com/likeBloodMoon/blender5-collada/releases)
[![Blender 5.0+](https://img.shields.io/badge/Blender-5.0%2B-orange.svg)](https://www.blender.org)
[![License: GPL v3+](https://img.shields.io/badge/License-GPLv3%2B-blue.svg)](LICENSE)
[![Featured on BlenderNation](https://img.shields.io/badge/Featured%20on-BlenderNation-E87D0D.svg)](https://www.blendernation.com/2026/12/03/collada-dae-import-and-export-for-blender-5-with-beamng-drive-vehicle-support/)

https://github.com/user-attachments/assets/49f6d55f-81a5-47ed-aedf-721308c2df74

<sub>ETK800 imported from etk800.zip with the 854_190d_A config. Renders: EEVEE.</sub>

<img src="docs/images/beamng_ardente.jpg" alt="BeamNG Cherrier Ardente imported from vivace.zip in Blender" width="820">

<sub>Cherrier Ardente S 310 DCT imported straight from the game's <code>vivace.zip</code>: factory paint, wheels, glass and interior (1.8.0). Studio, lighting and number plate added for the render. Rendered in Cycles.</sub>

[Install](#install) · [Features](#features) · [Benchmarks](#benchmarks-and-tests) · [BeamNG](#beamng-drive) · [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md)

</div>

Blender 5.0 removed the built-in COLLADA (`.dae`) importer and exporter. That broke game modding and engine pipelines that still run on `.dae`: BeamNG.drive, Second Life and OpenSim, Torque3D, Amnesia and others.

This extension is a full port of Blender 4.5.1's Collada I/O to Python, with the same `wm.collada_import` / `wm.collada_export` operators and options, so old scripts keep working. It also fixes bugs from the original and writes `.dae` files typically about a third smaller, and up to half on meshes with vertex colors or several UV maps. For BeamNG.drive it reads and writes `.cdae` and can import a whole vehicle config straight from the game's zips.

| | Blender 4.5.1 built-in | **This add-on (1.6.0)** |
| --- | :---: | :---: |
| Works in Blender 5.0 / 5.1 / 5.2 / 5.3 | ✗ | ✓ |
| Same operators and options as 4.5.1 | ✓ | ✓ |
| `.dae` file size (2M-triangle mesh, flat grid, best case) | 274 MB | **130 MB** |
| Export time (2M-triangle mesh, pure Python) | 3.2 s | 4.8 s |
| Import time (5,000 objects) | 6.1 s | **3.4 s** |
| Keeps custom normals through triangulation | ✗ | ✓ |
| Keep Quads (triangulate only n-gons) | ✗ | ✓ |
| BeamNG `.cdae` import and export | ✗ | ✓ |
| BeamNG vehicle import from `.zip` + `.pc` config | ✗ | ✓ experimental |

## Install

1. Download `collada_io-1.8.0.zip` from [Releases](https://github.com/likeBloodMoon/blender5-collada/releases/latest) (pure Python — works on Windows, Linux, and macOS).
2. Drag the `.zip` into Blender, or go to **Edit → Preferences → Get Extensions → ⌄ → Install from Disk…**
3. **Restart Blender after updating.** Blender keeps the old add-on code loaded until it restarts.

```bash
# or from the command line
blender --command extension install-file -r user_default -e collada_io-1.8.0.zip
```

Every release has a `SHA256SUMS.txt` to verify the download.

## Features

<table>
<tr>
<td width="50%" valign="top">

### Collada `.dae`
- `<triangles>`, `<polylist>`, `<polygons>` with holes, `<trifans>`, `<tristrips>`, `<lines>`, n-gons
- Custom split normals, kept exactly through triangulation (**Keep Normals**)
- **Keep Quads**: triangulate only n-gons
- Multiple UV maps, vertex colors, multiple materials
- Modifiers at viewport or render settings
- Instancing, empties, deep hierarchies, negative scale
- `.zae`, `.kmz` and `.zip` archives, read in memory
- Drag and drop, **File** menus, Collection Exporters

</td>
<td width="50%" valign="top">

### Rigs, animation, scene
- Armatures, skinning, bone roll, bone collections
- Objects parented to bones
- Shape keys (`<morph>`)
- Object and bone animation, sampled or as keyframe curves, on Blender 5's slotted Actions
- Perspective and ortho cameras, and Point, Sun, Spot and Area lights
- OpenSim / Second Life export option
- **Mark Sharp from Normals** for clean creases on game meshes

</td>
</tr>
<tr>
<td width="50%" valign="top">

### BeamNG `.cdae` (v31)
- Import: static and skinned meshes, LODs, collision meshes, node hierarchy, exact game normals
- Three normal modes: exact game normals, sharp edges, or raw GPU vertices
- Export `[Experimental]`: static meshes, optional Zstandard compression
- Reads all 7,165 v31 `.cdae` files shipped with BeamNG.drive 0.41.0 with 0 errors (2 legacy v26 files in `autotest.zip` are skipped as unsupported)

</td>
<td width="50%" valign="top">

### BeamNG vehicles `[Experimental]`
- Open a vehicle `.zip` or folder and pick a `.pc` config
- Resolves the config's parts, `$variables` and `$=` expressions, and pulls shared parts from `common.zip`
- Textures from all `*.materials.json` files in the car and `common.zip`, with shared materials and one warning listing missing textures
- Parts tagged with slot, part and config, and an import report in the `.blend`

</td>
</tr>
</table>

## Benchmarks and tests

Measured on 29 Nov 2026: add-on **1.6.0 (pure Python)** on Blender 5.3.0 against Blender 4.5.1 LTS's built-in C++ Collada, Windows x64. Your machine will differ.

### Speed and file size

| Test | This add-on (1.6.0) | Blender 4.5.1 C++ |
| --- | :---: | :---: |
| Export, 1M-triangle grid | 2.3 s | 1.5 s |
| Import, 1M-triangle grid | 5.0 s | 2.7 s |
| `.dae` size, 1M-triangle grid | **64 MB** | 134 MB |
| Export, 2M-triangle grid | 4.7 s | 3.1 s |
| Import, 2M-triangle grid | 9.9 s | 5.1 s |
| `.dae` size, 2M-triangle grid (flat grid, best case) | **130 MB** | 274 MB |
| Export, skinned 100k tris (64 bones) | 0.5 s | 0.2 s |
| Import, skinned 100k tris (64 bones) | 0.6 s | 0.3 s |
| Export, 5,000 separate objects | 1.6 s | 0.4 s |
| Import, 5,000 separate objects | **3.7 s** | 5.7 s |

Files are typically about a third smaller, and up to half on meshes with vertex colors or several UV maps, because repeated UVs and colors are written once instead of once per corner. Even in 100% pure Python (no compiled binaries), streaming XML writes and vectorized NumPy formatting keep large-mesh export within ~1.5× of Blender 4.5.1's C++ exporter, and importing thousands of separate objects is faster than 4.5.1.

Exporting thousands of separate objects got a lot faster in 1.5.4:

| Objects | 1.5.3 | 1.5.4 and later |
| ---: | :---: | :---: |
| 2,000 | 5.0 s | 0.6-0.7 s |
| 4,000 | 15.6 s | 1.2-1.4 s |
| 5,000 | 25.1 s | 1.7-2.0 s |

### Accuracy

Each test scene is built in Blender, exported, imported again and compared corner by corner (33 round-trip checks; a core set also runs in CI):

| What is checked | Covered |
| --- | --- |
| Vertex positions, hierarchies, negative scale | ✓ |
| Smooth, flat, sharp-edged and custom normals | ✓ |
| UV maps and byte vertex colors | ✓ |
| Armature rest pose, bone roll, skin weights | ✓ |
| Object and bone animation | ✓ |
| Cameras and lights | ✓ |
| `.cdae` normals vs the game's own files | 0.0000° median and p99 across 1,098,870 corners |

On every push, the legacy layout (`deduplicate_attributes=False`) is checked against Blender 4.5.1 itself: 19 export configurations with the same XML structure and float values within 1e-5.

### Robustness

| Test | Runs | Result |
| --- | :---: | --- |
| Export option combinations × test scenes | 882 | valid files, no broken references |
| Import option combinations | 567 | 0 failures |
| Hostile files: XXE, billion laughs, zip bomb, zip-slip | | refused, or nothing written outside the import |
| Malformed and truncated files | | clean error message, no crash |
| BeamNG game `.cdae` files (0.41.0) | 7,167 (7,165 v31 + 2 v26) | 0 parse errors (2 legacy v26 in `autotest.zip` cleanly refused) |
| CI on every push | Blender 5.0.1 + 5.3.0 | 4.5.1 parity, deep verification, accuracy gate, fuzzing, archive tests |

## Usage

Use **File → Import → Collada (.dae, .zae, .kmz, .zip)** and **File → Export → Collada (.dae)**, the BeamNG `.cdae` entries next to them, or drop a file into the viewport.

From Python the calls are the same as in Blender 4.5.1:

```python
import bpy

bpy.ops.wm.collada_import(filepath="/path/to/model.dae")
bpy.ops.wm.collada_export(filepath="/path/to/out.dae", triangulate=True, keep_normals=True)

# BeamNG: import one vehicle config straight from the game's zip
bpy.ops.wm.collada_import(
    filepath=r"C:\...\BeamNG.drive\content\vehicles\etk800.zip",
    beamng_config="vehicles/etk800/<config>.pc",
    beamng_parts_mode="CONFIG",   # or "CONFIG_PLUS_HIDDEN" / "ALL"
)
```

### Tip: clean sharp edges on import

Game meshes often come in with missed creases and stray sharp edges from rounding noise. Turn on **Mark Sharp from Normals** under **Import Data Options**, and adjust **Sharp Threshold** (default 1°).

| Default import | With **Mark Sharp from Normals** |
| :---: | :---: |
| ![Before: missed sharp edges on grille](docs/images/sharp_before_missed.jpg) | ![After: clean sharp edges on grille](docs/images/sharp_after_grille.jpg) |

![Imported vehicle fender with clean sharp edges](docs/images/sharp_after_fender.jpg)

## BeamNG.drive

<div align="center">

<img src="docs/images/beamng_ardente_engine.jpg" alt="Ardente engine bay after import" width="820">

<sub>The same import with the hood opened by hand: engine, battery and cooling parts come in with the config.</sub>

</div>

Open a vehicle `.zip` (for example `content\vehicles\etk800.zip`) and the **Import BeamNG Archive** dialog lists its `.pc` configs. Pick one and choose what to import:

| Parts mode | What you get |
| --- | --- |
| Only this config | just the meshes the config uses |
| Config + other parts hidden | everything, with unused parts in excluded collections |
| Everything | every mesh in the archive |

Textures come from every `*.materials.json` in the car's zip and in `common.zip`. In testing, the ETK800 got 17 of 17 color textures and the Covet 34 of 34. With **1.7**, flexbodies are placed in their in-game positions (`pos`/`rot`/`scale`, mirrored `nodeOffset`, `materialOverride`, and linked duplicates for repeated parts such as left/right wheels, tires, hubs, and brakes). With **1.8**, JBeam **props** (steering wheels, pedals, needles, shifters) are placed in their rest-pose in-game positions too (only props with missing or degenerate reference nodes fall back to **Needs placement**), and optional **light props** (`SPOTLIGHT`/`POINTLIGHT`) can be enabled via **Import Light Props**. With **Full PBR**, the car also gets its factory paint, ambient occlusion, clearcoat, layered trim and see-through glass, and headlights and indicators use their real light materials.

<details>
<summary><b>.cdae details and verification</b></summary>

<br>

- Format: v31 only (BeamNG.drive 0.40.x). Legacy v26 files are refused with a clear message.
- Import: `StandardMesh` and `SkinMesh` (armature, vertex groups, Armature modifier), `Quat16` node hierarchy, triangles, strips and fans, UV0/UV1, sRGB vertex colors, materials, LODs (highest only, or all levels in per-detail collections), optional collision meshes. Animation sequences are skipped with a notice.
- Normals modes:
  - Exact (default): welds GPU-split vertices and keeps the game's normals as custom normals (0.0000° median, 0.028° p99 round-trip error), and also marks hard edges sharp.
  - Sharp edges: turns creases into sharp edges, so shading updates as you edit.
  - Unmerged: raw GPU vertices, for debugging.
- Export `[Experimental]`: static meshes only, not yet confirmed in-game. BeamNG rebuilds `.cdae` from `.dae` on first load anyway, so `.dae` is still the recommended export for mods.
- Verification:
  - All 7,165 v31 files from BeamNG.drive 0.41.0 parsed with 0 errors (7,167 total across 176 archives in 17.9 s, read-only; 2 legacy v26 files in `autotest.zip` cleanly refused as unsupported).
  - Paired `.dae` vs `.cdae` on 396 objects: 0 m position error, max 0.04° rotation error (`Quat16`), exact UVs, ≤ 1/255 color difference, 100% material match.
  - Export round trip on the same 396 objects: 0 difference on every shape value, bounds, UVs and materials.
  - Game files are never committed. CI uses synthetic files only. See [`docs/cdae_format.md`](docs/cdae_format.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

</details>

## What's next

| Version | Focus |
| --- | --- |
| 1.9 | Vehicle report & BeamNG Check v2, v1.5 material JSON export, Roles-style static-prop export |
| 2.0 | One-click vehicle import (drop Experimental label), full vanilla-vehicle regression scan, refreshed benchmarks |

The full plan is in [ROADMAP.md](ROADMAP.md). For common BeamNG/Blender issues see [`docs/troubleshooting.md`](docs/troubleshooting.md), and for full speed/accuracy numbers see [`docs/benchmarks.md`](docs/benchmarks.md).

## Building from source

```bash
blender --command extension validate io_scene_collada
blender --command extension build --source-dir io_scene_collada --output-dir dist
```

The code is split into small modules under `io_scene_collada/importer/` and `io_scene_collada/exporter/`. [`docs/architecture.md`](docs/architecture.md) maps each module to the Blender 4.5.1 C++ source it came from. See [CONTRIBUTING.md](CONTRIBUTING.md) for the dev setup and test suites.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE). Based on Blender 4.5.1 LTS Collada I/O.
