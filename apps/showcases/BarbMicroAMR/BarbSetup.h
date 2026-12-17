//======================================================================================================================
//
//  BarbMicroAMR — Microscale feather barb/barbule permeability solver in waLBerla
//  Configuration, unit conversion, and convergence parameters matching FLUIDX3D_MICRO_LBM.
//
//======================================================================================================================

#pragma once

#include "core/Abort.h"
#include "core/DataTypes.h"
#include "core/config/Config.h"
#include "core/logging/Logging.h"
#include "core/math/Vector3.h"

#include "lbm_generated/refinement/RefinementScaling.h"

#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace barb_amr
{

using namespace walberla;

struct BarbConfig
{
   // Domain & CAD geometry (FreeCAD_BarbBarbuleMicroscale_SOLID_EXPORT.stl in mm)
   std::string meshFile = "stl/FreeCAD_BarbBarbuleMicroscale_SOLID_EXPORT.stl";
   real_t Lx_mm = real_c(0.26);
   real_t Ly_mm = real_c(0.20);
   real_t Lz_mm = real_c(0.50);
   real_t solidZMin_mm = real_c(0.124875);
   real_t solidZMax_mm = real_c(0.375126);
   real_t cadSolidVolume_mm3 = real_c(0.0015551);

   // Physical fluid & driving pressure (air, dP = 13.5 Pa over periodic Lz)
   real_t dP_Pa = real_c(13.5);
   real_t rho_si = real_c(1.2);
   real_t nu_si = real_c(1.5e-5);

   // BlockForest & refinement
   Vector3< uint_t > rootBlocks{ 13u, 10u, 25u };
   Vector3< uint_t > cellsPerBlock{ 20u, 20u, 20u };
   uint_t refinementLevels = 1u; // 0 = uniform root; 1 -> 0.5 um; 2 -> 0.25 um (with 13x10x25 & 20^3)
   real_t surfaceRefinementDistance_mm = real_c(0.006); // 6 um around solid surfaces
   real_t barbuleFocusZMin_mm = real_c(0.115);
   real_t barbuleFocusZMax_mm = real_c(0.270);
   uint_t ramusMaxLevelOffset = 1u; // coarsen ramus above barbuleFocusZMax by this many levels
   bool excludeInteriorBlocks = true;
   bool writeSetupForestAndReturn = false;

   // Numerics & runtime
   real_t tauFinest = real_c(1.1); // relaxation time on finest level (TRT Lambda = 3/16)
   std::string obstacleBC = "NoSlipBouzidi"; // "NoSlipBouzidi" or "NoSlip"
   uint_t minCoarseSteps = 2000u;
   uint_t maxCoarseSteps = 200000u;
   uint_t checkIntervalCoarseSteps = 500u;
   real_t convTol = real_c(1.0e-4);
   real_t continuityTol = real_c(5.0e-3);
   bool gpuEnabledMPI = false;
   Vector3< int > innerOuterSplit{ 1, 1, 1 };

   // Output
   uint_t vtkWriteFrequency = 0u; // coarse steps (0 = only final VTK if writeFinalVTK=true)
   bool writeFinalVTK = true;
   bool writeDomainVTK = true;
   std::string outputDir = "export";
   real_t remainingTimeLoggerFrequency = real_c(10.0);

   // Derived quantities (coarse level 0)
   bool useRefinementCorrection = false;
   real_t dx0_mm = real_c(0.0);
   real_t dx0_si = real_c(0.0);
   real_t dt0_si = real_c(0.0);
   real_t nu0_lb = real_c(0.0);
   real_t tau0 = real_c(0.0);
   real_t omega0 = real_c(0.0);
   real_t fz0_lb = real_c(0.0);
   real_t u_si_per_lb = real_c(0.0);

   // Per-level quantities
   std::vector< real_t > dx_mm;
   std::vector< real_t > dx_si;
   std::vector< real_t > dt_si;
   std::vector< real_t > tau;
   std::vector< real_t > omega;
   std::vector< real_t > fz_lb;

   void parseAndCompute(const Config& config)
   {
      if (config.getNumBlocks("DomainSetup") > 0)
      {
         auto dom = config.getOneBlock("DomainSetup");
         meshFile = dom.getParameter< std::string >("meshFile", meshFile);
         Lx_mm = dom.getParameter< real_t >("Lx_mm", Lx_mm);
         Ly_mm = dom.getParameter< real_t >("Ly_mm", Ly_mm);
         Lz_mm = dom.getParameter< real_t >("Lz_mm", Lz_mm);
         solidZMin_mm = dom.getParameter< real_t >("solidZMin_mm", solidZMin_mm);
         solidZMax_mm = dom.getParameter< real_t >("solidZMax_mm", solidZMax_mm);
         cadSolidVolume_mm3 = dom.getParameter< real_t >("cadSolidVolume_mm3", cadSolidVolume_mm3);
         rootBlocks = dom.getParameter< Vector3< uint_t > >("rootBlocks", rootBlocks);
         cellsPerBlock = dom.getParameter< Vector3< uint_t > >("cellsPerBlock", cellsPerBlock);
      }

      if (config.getNumBlocks("Refinement") > 0)
      {
         auto ref = config.getOneBlock("Refinement");
         refinementLevels = ref.getParameter< uint_t >("refinementLevels", refinementLevels);
         surfaceRefinementDistance_mm =
            ref.getParameter< real_t >("surfaceRefinementDistance_mm", surfaceRefinementDistance_mm);
         barbuleFocusZMin_mm = ref.getParameter< real_t >("barbuleFocusZMin_mm", barbuleFocusZMin_mm);
         barbuleFocusZMax_mm = ref.getParameter< real_t >("barbuleFocusZMax_mm", barbuleFocusZMax_mm);
         ramusMaxLevelOffset = ref.getParameter< uint_t >("ramusMaxLevelOffset", ramusMaxLevelOffset);
         excludeInteriorBlocks = ref.getParameter< bool >("excludeInteriorBlocks", excludeInteriorBlocks);
         writeSetupForestAndReturn =
            ref.getParameter< bool >("writeSetupForestAndReturn", writeSetupForestAndReturn);
      }

      if (config.getNumBlocks("Parameters") > 0)
      {
         auto par = config.getOneBlock("Parameters");
         dP_Pa = par.getParameter< real_t >("dP_Pa", dP_Pa);
         rho_si = par.getParameter< real_t >("rho_si", rho_si);
         nu_si = par.getParameter< real_t >("nu_si", nu_si);
         tauFinest = par.getParameter< real_t >("tauFinest", tauFinest);
         obstacleBC = par.getParameter< std::string >("obstacleBC", obstacleBC);
         minCoarseSteps = par.getParameter< uint_t >("minCoarseSteps", minCoarseSteps);
         maxCoarseSteps = par.getParameter< uint_t >("maxCoarseSteps", maxCoarseSteps);
         checkIntervalCoarseSteps =
            par.getParameter< uint_t >("checkIntervalCoarseSteps", checkIntervalCoarseSteps);
         convTol = par.getParameter< real_t >("convTol", convTol);
         continuityTol = par.getParameter< real_t >("continuityTol", continuityTol);
         gpuEnabledMPI = par.getParameter< bool >("gpuEnabledMPI", gpuEnabledMPI);
         innerOuterSplit = par.getParameter< Vector3< int > >("innerOuterSplit", innerOuterSplit);
      }

      if (config.getNumBlocks("Output") > 0)
      {
         auto out = config.getOneBlock("Output");
         vtkWriteFrequency = out.getParameter< uint_t >("vtkWriteFrequency", vtkWriteFrequency);
         writeFinalVTK = out.getParameter< bool >("writeFinalVTK", writeFinalVTK);
         writeDomainVTK = out.getParameter< bool >("writeDomainVTK", writeDomainVTK);
         outputDir = out.getParameter< std::string >("outputDir", outputDir);
         remainingTimeLoggerFrequency =
            out.getParameter< real_t >("remainingTimeLoggerFrequency", remainingTimeLoggerFrequency);
      }

      // Validate block size requirements for waLBerla refinement + NonuniformGeneratedGPUPdfPackInfo
      useRefinementCorrection = (refinementLevels > 0u) &&
                                (cellsPerBlock[0] >= uint_t{ 16 } &&
                                 cellsPerBlock[1] >= uint_t{ 16 } &&
                                 cellsPerBlock[2] >= uint_t{ 16 });
      for (uint_t d = 0; d < 3; ++d)
      {
         if (cellsPerBlock[d] < uint_t{ 4 } && refinementLevels > 0)
         {
            WALBERLA_ABORT("Refinement requires cellsPerBlock >= 4 in every dimension (got " << cellsPerBlock << ").");
         }
         if (cellsPerBlock[d] % 2 != 0 && refinementLevels > 0)
         {
            WALBERLA_ABORT("Nonuniform PDF packing requires even cellsPerBlock in every dimension (got "
                           << cellsPerBlock << ").");
         }
      }
      if (refinementLevels > 0u && !useRefinementCorrection)
      {
         WALBERLA_LOG_INFO_ON_ROOT("cellsPerBlock < 16: disabling mesh::BoundarySetup::refinementCorrection "
                                   "(relying on surfaceRefinementDistance_mm to keep walls inside fine blocks).");
      }

      const real_t dx_x = Lx_mm / real_c(rootBlocks[0] * cellsPerBlock[0]);
      const real_t dx_y = Ly_mm / real_c(rootBlocks[1] * cellsPerBlock[1]);
      const real_t dx_z = Lz_mm / real_c(rootBlocks[2] * cellsPerBlock[2]);
      if (std::abs(dx_x - dx_y) > real_c(1e-7) || std::abs(dx_x - dx_z) > real_c(1e-7))
      {
         WALBERLA_ABORT("Cells must be cubic! Got dx=" << dx_x << ", dy=" << dx_y << ", dz=" << dx_z << " mm.");
      }

      if (tauFinest <= real_c(0.5))
      {
         WALBERLA_ABORT("tauFinest must be > 0.5 (got " << tauFinest << ").");
      }

      if (obstacleBC != "NoSlipBouzidi" && obstacleBC != "NoSlip")
      {
         WALBERLA_ABORT("obstacleBC must be 'NoSlipBouzidi' or 'NoSlip' (got '" << obstacleBC << "').");
      }

      // Acoustic scaling across refinement levels:
      //   dx_l = dx_0 / 2^l, dt_l = dt_0 / 2^l
      //   nu_lb(l) = nu_lb(0) * 2^l  =>  (tau_l - 0.5) = (tau_0 - 0.5) * 2^l
      //   f_lb(l)  = (dP / (Lz * rho)) * dt_l^2 / dx_l = f_lb(0) / 2^l
      const real_t fineScale = real_c(uint_t{ 1 } << refinementLevels);
      dx0_mm = dx_x;
      dx0_si = dx0_mm * real_c(1.0e-3);

      const real_t nuFinest_lb = (tauFinest - real_c(0.5)) / real_c(3.0);
      nu0_lb = nuFinest_lb / fineScale;
      tau0 = real_c(0.5) + real_c(3.0) * nu0_lb;
      omega0 = real_c(1.0) / tau0;

      if (tau0 <= real_c(0.515))
      {
         WALBERLA_LOG_WARNING_ON_ROOT("Coarse level tau0 = " << tau0
                                                            << " is very close to 0.5; consider raising tauFinest.");
      }

      dt0_si = nu0_lb * dx0_si * dx0_si / nu_si;
      u_si_per_lb = dx0_si / dt0_si;

      const real_t Lz_si = Lz_mm * real_c(1.0e-3);
      const real_t accel_si = dP_Pa / (Lz_si * rho_si); // [m / s^2]
      fz0_lb = accel_si * (dt0_si * dt0_si) / dx0_si;

      const uint_t numLevels = refinementLevels + 1u;
      dx_mm.resize(numLevels);
      dx_si.resize(numLevels);
      dt_si.resize(numLevels);
      tau.resize(numLevels);
      omega.resize(numLevels);
      fz_lb.resize(numLevels);

      for (uint_t l = 0; l < numLevels; ++l)
      {
         const real_t scale = real_c(uint_t{ 1 } << l);
         dx_mm[l] = dx0_mm / scale;
         dx_si[l] = dx0_si / scale;
         dt_si[l] = dt0_si / scale;
         omega[l] = lbm_generated::relaxationRateScaling(omega0, l);
         tau[l] = real_c(1.0) / omega[l];
         fz_lb[l] = fz0_lb / scale;
      }
   }

   void logSummaryOnRoot() const
   {
      std::ostringstream oss;
      oss << std::setprecision(6);
      oss << "==================== BarbMicroAMR Configuration ====================\n"
          << "  STL mesh:       " << meshFile << "\n"
          << "  Domain [mm]:    [0, " << Lx_mm << "] x [0, " << Ly_mm << "] x [0, " << Lz_mm << "] (periodic X,Y,Z)\n"
          << "  Root blocks:    " << rootBlocks << "  |  Cells/block: " << cellsPerBlock << "\n"
          << "  Refinement:     " << refinementLevels << " refinements (" << (refinementLevels + 1u)
          << " levels), surface dist = " << surfaceRefinementDistance_mm * real_c(1e3) << " um\n"
          << "  Barbule focus:  z in [" << barbuleFocusZMin_mm * real_c(1e3) << ", "
          << barbuleFocusZMax_mm * real_c(1e3) << "] um (ramus offset = " << ramusMaxLevelOffset << ")\n"
          << "  Obstacle BC:    " << obstacleBC << "  |  Collision: TRT (Lambda = 3/16) + Guo forcing\n"
          << "  dP_Pa = " << dP_Pa << " Pa, rho_si = " << rho_si << " kg/m^3, nu_si = " << nu_si << " m^2/s\n"
          << "  Velocity scale: 1 u_lb = " << u_si_per_lb << " m/s (acoustic invariant across all levels)\n"
          << "  Per-level lattice parameters:\n";
      for (uint_t l = 0; l < dx_mm.size(); ++l)
      {
         oss << "    Level " << l << ": dx = " << dx_mm[l] * real_c(1e3) << " um, dt = "
             << dt_si[l] * real_c(1e9) << " ns, tau = " << tau[l] << ", omega = " << omega[l]
             << ", fz_lb = " << fz_lb[l] << "\n";
      }
      oss << "======================================================================";
      WALBERLA_LOG_INFO_ON_ROOT(oss.str());
   }
};

} // namespace barb_amr
