# Benchmarks (v1.6.0 Pure Python)

All numbers below were measured on **29 Nov 2026** on **Windows 11 x64 (12 logical CPUs)** comparing **blender5-collada 1.6.0 (100% pure Python)** on **Blender 5.3.0** against **Blender 4.5.1 LTS's built-in C++ OpenCOLLADA** importer/exporter.

## Speed and file size (`.dae`)

| Test scene | v1.5.8 (Pure Python) | **v1.6.0 (Pure Python)** | Blender 4.5.1 C++ | Notes |
| --- | :---: | :---: | :---: | --- |
| 1M-tri grid export | 4.14 s | **2.31 s** | 1.52 s | 1.79× faster than 1.5.8 |
| 1M-tri grid import | 5.77 s | **5.04 s** (`3.70 s` w/ Fast Exact Normals) | 2.68 s | Zero-split token counting + DOM release |
| 1M-tri `.dae` size | 64.3 MB | **64.3 MB** | 134.3 MB | **52% smaller** (lossless attribute dedup) |
| 2M-tri grid export | 8.20 s | **4.73 s** | 3.13 s | 1.73× faster than 1.5.8 |
| 2M-tri grid import | 11.34 s | **9.91 s** | 5.11 s | Bounded peak RAM |
| 2M-tri `.dae` size | 130.1 MB | **130.1 MB** | 273.5 MB | **52% smaller** |
| Skinned 100k tris / 64 bones export | 0.80 s | **0.50 s** | 0.24 s | 1.60× faster than 1.5.8 |
| Skinned 100k tris / 64 bones import | 0.67 s | **0.63 s** | 0.25 s | Vectorized shape keys & weights |
| 5,000 separate cubes export | 1.71 s | **1.55 s** | 0.41 s | Batched cleanup + parent map |
| 5,000 separate cubes import | 3.66 s | **3.69 s** | 5.71 s | **1.55× faster than 4.5.1 C++** |

## `.cdae` (v31) throughput and accuracy

- **Corpus scan:** All 7,165 v31 `.cdae` files from BeamNG.drive 0.41.0 parsed in **17.9 s** with **0 errors** (7,167 total across 176 archives; 2 legacy v26 files in `autotest.zip` cleanly refused as unsupported).
- **Normal accuracy:** `0.0000°` median and `0.0000°` p99 error across 1,098,870 corners against BeamNG's paired `.dae` geometry.
- **Dense `.cdae` import (`midtruck.cdae`, 280,787 tris):** `1.62 s` (Exact) / `1.55 s` (Sharp).

## Accuracy & parity gates

Every push runs:
- **19/19** export structural/float byte-parity checks against Blender 4.5.1 LTS (`deduplicate_attributes=False`, max float delta `≤ 1e-5`).
- **9/9** import parity checks + **33/33** deep cross-version & full-cycle round-trip checks.
- **33** corner-by-corner round-trip accuracy checks (11 self-checks, 11 `.dae`, 11 `.cdae`) (`tests/test_accuracy_roundtrip.py`).
- **200** fuzz iterations + malformed `.dae`, archive security, `.cdae`, and BeamNG config suites.

## Reproducing locally

See [`docs/profiling.md`](profiling.md) for `cProfile` breakdowns, and run:

```bash
python tests/run_parity_tests.py
python tests/test_accuracy_roundtrip.py
```
