# BarbMicroAMR — Feather Barb/Barbule 3D Octree AMR in waLBerla (v7.4)

This showcase implements **Option 1** for the microscale feather barb/barbule permeability geometry (`FreeCAD_BarbBarbuleMicroscale_SOLID_EXPORT.stl`):

- **3D block-structured octree AMR (`SetupBlockForest` + `DistanceOctree`):** Refines only within a narrow band (`5–6 μm`) around solid barbule surfaces while keeping the outer top/bottom plenums at `1.0 μm` and (optionally) keeping the coarser upper barb ramus at `0.5 μm`.
- **TRT collision (Λ = 3/16) + Guo volume forcing:** Matches the exact FluidX3D setup (`dP = 13.5 Pa` over periodic `Lz = 0.50 mm`, `rho = 1.2 kg/m^3`, `nu = 1.5e-5 m^2/s`) using per-level acoustically scaled `omegaField` and `fzField`.
- **Linear Bouzidi curved wall BC (`NoSlipLinearBouzidi`):** Sub-voxel wall placement computed from the `DistanceOctree` (with periodic-seam bisection fallback) and automatic bounce-back fallback in 1-voxel throats.
- **CUDA GPU & MPI support (`BasicRecursiveTimeStepGPU` + `NonUniformGPUScheme`):** Targets CSF3 `gpuA` (A100 80 GB) / `gpuL` (L40S), as well as CPU MPI builds.

---

## Files

| File | Purpose |
| :--- | :--- |
| `BarbMicroAMR.py` | `lbmpy` / `pystencils` code generator (D3Q19 `esopull`, TRT Λ=3/16, Guo forcing, `NoSlip` + `NoSlipLinearBouzidi`) |
| `BarbMicroAMR.cpp` | Main CUDA/CPU simulation driver, multi-level flux integration, convergence check, CSV & VTK output |
| `BarbSetup.h` | `.prm` parser, block/cell validation (`>= 16` even cells/block), acoustic level scaling |
| `BarbGeometry.h` | STL `DistanceOctree` loader, periodic signed distance, `PeriodicBouzidiWallDistance`, `BarbRefinementSelection` |
| `barb_micro_0_5um.prm` | 3-level (`2.0 → 1.0 → 0.5 μm`) validation preset matching FluidX3D 0.5 μm |
| `barb_micro_0_25um.prm` | 4-level (`2.0 → 1.0 → 0.5 → 0.25 μm`) high-res barbule gap preset |
| `barb_micro_dryrun.prm` | Prints block counts, cell reduction factor, and VRAM estimate, writes `SetupBlockForest.vtk`, and exits |
| `barb_micro_local_test.prm` | Fast low-res laptop check (`5.0 → 2.5 μm`, `rootBlocks <2,2,5>`, `cellsPerBlock <26,20,20>`) |
| `run_local_wsl.sh` / `run_local_laptop.ps1` | Local WSL2 Ubuntu-24.04 CPU/MPI build & run wrappers |
| `submit_walberla_csf3.sh` | CSF3 build & Slurm submission script |

---

## Local Laptop Verification (WSL2 Ubuntu-24.04)

Because waLBerla v7.4 targets Linux/GCC (no MSVC support), use the included WSL2 wrapper from PowerShell to compile and run a fast low-resolution (`5.0 → 2.5 μm`) MPI test locally on your laptop:

```powershell
cd "C:\Users\m58387as\OneDrive - The University of Manchester\LBM\walberla\apps\showcases\BarbMicroAMR"
.\run_local_laptop.ps1 -Prm barb_micro_local_test.prm -Ranks 8
```

This builds into `~/walberla_build_local` inside WSL2 (keeping OneDrive clean) and copies `convergence.dat` and `barbs_results.csv` to `local_results/<case>/`. You can also run `.\run_local_laptop.ps1 -Prm barb_micro_dryrun.prm -Ranks 1` to check the exact 0.25 μm octree block/VRAM numbers locally before submitting to CSF3.

---

## Quick Start on CSF3 (UoM HPC)

1. Sync `walberla/` to CSF3 (e.g., `~/walberla`) and make the script executable:
   ```bash
   cd ~/walberla/apps/showcases/BarbMicroAMR
   chmod +x submit_walberla_csf3.sh
   ```
2. Build the CUDA binary (A100 = SM `80`; use `89` for L40S):
   ```bash
   ./submit_walberla_csf3.sh build_gpu 80
   ```
3. Run an instant block/VRAM dry-run for the `0.25 μm` octree:
   ```bash
   ./submit_walberla_csf3.sh dryrun dry_025um
   ```
4. Submit production runs on `gpuA`:
   ```bash
   ./submit_walberla_csf3.sh gpuA barb_0_5um  barb_micro_0_5um.prm
   ./submit_walberla_csf3.sh gpuA barb_0_25um barb_micro_0_25um.prm 08:00:00
   ```

Outputs (`convergence.dat`, `barbs_results.csv`, and multi-level ParaView VTK files in `vtk_out/`) are written under `~/scratch/WALBERLA_BARB_AMR/<CASE_NAME>/export_*/`.
