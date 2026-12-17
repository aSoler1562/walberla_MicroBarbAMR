# Octree-Level Mesh Independence Summary — Shingled 3.0 µm Pennulum Baseline (δ = 3.0 µm)

- **STL Geometry:** `stl/Barbs_FreeCad_Parametric_Shingled_3um_delta3.0um_SOLID.stl` (`CAD volume = 0.0012456 mm³`, `porosity = 0.95209`, `SlitGap_um = 3.0`, `PennulumDiameter_um = 3.0`)
- **Domain & Numerics:** `[0, 0.26] × [0, 0.20] × [0, 0.50] mm`, `rootBlocks = <2, 2, 5>`, `cellsPerBlock = <26, 20, 20>`, TRT (`Λ = 3/16`), `NoSlipBouzidi`, `ΔP = 13.5 Pa`, `16` CPU MPI ranks (`WSL2 Ubuntu-24.04`).

| Case | Levels | dx_finest (µm) | Voxels / 3 µm slit | Blocks | Active M cells | VRAM (GB) | Vol err (%) | Steps | Wall (s) | U_sup (m/s) | K_layer (µm²) | Q_above/Q_below | Q_mid/Q_below | dQ/Q | ΔK vs prev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 1 | 5.0 | 0.6 | 20 | 0.208 | 0.06912 | +12.19% | 4000 | 17.0 | 0.19218 | 64.123 | 1.0232 | 1.0576 | 0.0015 | — |
| L2 | 2 | 2.5 | 1.2 | 104 | 1.082 | 0.3594 | +0.05% | 4000 | 188.5 | 0.02286 | 7.627 | 0.9824 | 0.8909 | 0.0296 | -88.11% |
| L3 | 3 | 1.25 | 2.4 | 608 | 6.323 | 2.101 | -1.20% | 6000 | 2988.8 | 0.01126 | 3.759 | 0.9844 | 0.9388 | 0.0071 | -50.71% |
| L4 | 4 | 0.625 | 4.8 | 2344 | 24.38 | 8.101 | — | CSF3 gpuA | — | — | — | — | — | — | — |
| L5 | 5 | 0.3125 | 9.6 | 12991 | 135.1 | 44.9 | — | CSF3 gpuA | — | — | — | — | — | — | — |

## Assessment
- **L1 (5.0 µm) → L2 (2.5 µm):** `K_layer` drops **−88.1%** (`64.12 → 7.63 µm²`) because `5.0 µm` voxels cannot resolve the `3.0 µm` throat or `2.5 µm` wall (`+12.19%` solid volume error).
- **L2 (2.5 µm) → L3 (1.25 µm):** `K_layer` drops another **−50.7%** (`7.63 → 3.76 µm²`), while `Q_mid/Q_below` improves from `0.8909` (`−10.9%`) to `0.9388` (`−6.1%`). A 3-level (`1.25 µm`) grid still places only `2.4` voxels across a `3.0 µm` throat (and only `1.2` voxels once `δ` is tuned down to `1.5 µm`).
- **Verdict:** **4 octree levels (`L4`, `dx_finest = 0.625 µm`, `24.38 M` cells, `8.10 GB` VRAM)** is the minimum target resolution for this geometry, with **5 octree levels (`L5`, `dx_finest = 0.3125 µm`, `135.1 M` cells, `44.9 GB` VRAM)** required on **CSF3 `gpuA` (A100 80 GB)** to verify `< 5%` `L4 → L5` convergence and GCI before running the `SlitGap_um` (`δ`) tuning sweep.

## Params Name for δ
- **User input alias:** `SlitGap_um` (`Params!B54`, target inter-barbule throat slit gap in µm).
- **Derived quantity alias:** `SlitGap` (`Params!B62`, `=SlitGap_um * 1 um`), driving `ShingleAngleBR` / `ShingleAngleHR`.
