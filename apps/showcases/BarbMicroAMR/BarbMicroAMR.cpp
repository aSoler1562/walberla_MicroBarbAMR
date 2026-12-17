//======================================================================================================================
//
//  BarbMicroAMR — Microscale feather barb/barbule permeability solver using waLBerla 3D octree AMR,
//  CUDA/CPU codegen (TRT Lambda = 3/16 + Guo volume forcing), and Bouzidi sub-voxel curved wall BCs.
//
//======================================================================================================================

#include "blockforest/Initialization.h"
#include "blockforest/SetupBlockForest.h"
#include "blockforest/StructuredBlockForest.h"
#include "blockforest/communication/NonUniformBufferedScheme.h"
#include "blockforest/loadbalancing/StaticCurve.h"

#include "core/Abort.h"
#include "core/DataTypes.h"
#include "core/Environment.h"
#include "core/SharedFunctor.h"
#include "core/logging/Logging.h"
#include "core/math/AABB.h"
#include "core/math/Vector3.h"
#include "core/mpi/MPIManager.h"
#include "core/mpi/Reduce.h"
#include "core/timing/RemainingTimeLogger.h"
#include "core/timing/Timer.h"
#include "core/timing/TimingPool.h"

#include "field/AddToStorage.h"
#include "field/FlagField.h"
#include "field/vtk/FlagFieldCellFilter.h"
#include "field/vtk/VTKWriter.h"

#include "geometry/InitBoundaryHandling.h"

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
#   include "gpu/AddGPUFieldToStorage.h"
#   include "gpu/DeviceSelectMPI.h"
#   include "gpu/ErrorChecking.h"
#   include "gpu/FieldCopy.h"
#   include "gpu/HostFieldAllocator.h"
#   include "gpu/communication/NonUniformGPUScheme.h"
#endif

#include "lbm/BlockForestEvaluation.h"

#include "lbm_generated/communication/NonuniformGeneratedPdfPackInfo.h"
#include "lbm_generated/evaluation/PerformanceEvaluation.h"
#include "lbm_generated/field/AddToStorage.h"
#include "lbm_generated/field/PdfField.h"
#include "lbm_generated/refinement/BasicRecursiveTimeStep.h"

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
#   include "lbm_generated/gpu/AddToStorage.h"
#   include "lbm_generated/gpu/BasicRecursiveTimeStepGPU.h"
#   include "lbm_generated/gpu/GPUPdfField.h"
#   include "lbm_generated/gpu/NonuniformGeneratedGPUPdfPackInfo.h"
#endif

#include "mesh/blockforest/BlockExclusion.h"
#include "mesh/boundary/BoundarySetup.h"

#include "timeloop/SweepTimeloop.h"
#include "vtk/VTKOutput.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

#include "BarbGeometry.h"
#include "BarbMicroAMRInfoHeader.h"
#include "BarbSetup.h"

namespace barb_amr
{

using namespace walberla;

constexpr uint_t FieldGhostLayer{ 2 };
constexpr uint_t FlagGhostLayer{ 2 };

using StorageSpecification_T = lbm::BarbMicroAMRStorageSpecification;
using LBMCommunicationStencil_T = StorageSpecification_T::CommunicationStencil;
using PdfField_T = lbm_generated::PdfField< StorageSpecification_T >;

using SweepCollection_T = lbm::BarbMicroAMRSweepCollection;

using flag_t = walberla::uint32_t;
using FlagField_T = FlagField< flag_t >;
using BoundaryCollection_T = lbm::BarbMicroAMRBoundaryCollection< FlagField_T >;

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
using GPUPdfField_T = lbm_generated::GPUPdfField< StorageSpecification_T >;
using gpu::communication::NonUniformGPUScheme;
using lbm_generated::NonuniformGeneratedGPUPdfPackInfo;
#else
using blockforest::communication::NonUniformBufferedScheme;
using lbm_generated::NonuniformGeneratedPdfPackInfo;
#endif

const FlagUID& FluidFlagUID()
{
   static const FlagUID uid("Fluid");
   return uid;
}
const FlagUID& NoSlipFlagUID()
{
   static const FlagUID uid("NoSlip");
   return uid;
}
const FlagUID& NoSlipBouzidiFlagUID()
{
   static const FlagUID uid("NoSlipBouzidi");
   return uid;
}

// Integrate SI volumetric flow rate Q_z [m^3/s] across horizontal plane z = zTarget_mm
// across all octree refinement levels and MPI ranks without double-counting.
double integratePlaneFlowRateSI(const shared_ptr< StructuredBlockForest >& blocks,
                                const BlockDataID velocityFieldCpuId,
                                const BlockDataID flagFieldId,
                                const FlagUID& fluidUID,
                                const BarbConfig& cfg,
                                const real_t zTarget_mm)
{
   double localQ = 0.0;
   for (auto& block : *blocks)
   {
      const uint_t level = blocks->getLevel(block);
      const real_t dx_mm = cfg.dx_mm[level];
      const double cellArea_m2 = double(cfg.dx_si[level]) * double(cfg.dx_si[level]);

      const auto* velField = block.getData< VelocityField_T >(velocityFieldCpuId);
      const auto* flagField = block.getData< FlagField_T >(flagFieldId);
      const auto fluidFlag = flagField->getFlag(fluidUID);
      const AABB blockAABB = block.getAABB();

      if (zTarget_mm < blockAABB.zMin() || zTarget_mm >= blockAABB.zMax()) continue;

      const cell_idx_t zIdx = cell_idx_c(std::floor((zTarget_mm - blockAABB.zMin()) / dx_mm));
      if (zIdx < cell_idx_t{ 0 } || zIdx >= cell_idx_c(velField->zSize())) continue;

      const cell_idx_t nx = cell_idx_c(velField->xSize());
      const cell_idx_t ny = cell_idx_c(velField->ySize());
      for (cell_idx_t y = 0; y < ny; ++y)
      {
         for (cell_idx_t x = 0; x < nx; ++x)
         {
            if (flagField->isFlagSet(x, y, zIdx, fluidFlag))
            {
               const double uz_si = double(velField->get(x, y, zIdx, 2)) * double(cfg.u_si_per_lb);
               localQ += uz_si * cellArea_m2;
            }
         }
      }
   }

   mpi::allReduceInplace(localQ, mpi::SUM);
   return localQ;
}

void logSetupBlockForestStats(const SetupBlockForest& setupBfs, const BarbConfig& cfg)
{
   const uint_t nBlocks = setupBfs.getNumberOfBlocks();
   const uint_t cellsPerBlk = cfg.cellsPerBlock[0] * cfg.cellsPerBlock[1] * cfg.cellsPerBlock[2];
   const uint_t cellsPerBlkGL = (cfg.cellsPerBlock[0] + 2u * FieldGhostLayer) *
                                (cfg.cellsPerBlock[1] + 2u * FieldGhostLayer) *
                                (cfg.cellsPerBlock[2] + 2u * FieldGhostLayer);
   const uint64_t totalCells = uint64_t(nBlocks) * uint64_t(cellsPerBlk);
   const uint64_t totalCellsGL = uint64_t(nBlocks) * uint64_t(cellsPerBlkGL);

   const uint64_t uniformFineCells =
      uint64_t(cfg.rootBlocks[0] * cfg.cellsPerBlock[0] * (uint_t{ 1 } << cfg.refinementLevels)) *
      uint64_t(cfg.rootBlocks[1] * cfg.cellsPerBlock[1] * (uint_t{ 1 } << cfg.refinementLevels)) *
      uint64_t(cfg.rootBlocks[2] * cfg.cellsPerBlock[2] * (uint_t{ 1 } << cfg.refinementLevels));

   // PDFs (19 inplace) + omegaField (1) + fzField (1) + velocity (3) + density (1) = 25 values/cell
   const uint64_t pdfValues = StorageSpecification_T::inplace ? Stencil_T::Q : 2u * Stencil_T::Q;
   const uint64_t valuesPerCell = pdfValues + 1u + 1u + 3u + 1u;
   const double bytesPerVal = double(sizeof(StorageSpecification_T::value_type));
   const double vramGB = double(totalCellsGL) * double(valuesPerCell) * bytesPerVal * 1.0e-9;

   std::ostringstream oss;
   oss << std::setprecision(4);
   oss << "====================== BlockForest Statistics ======================\n"
       << "  Total blocks:         " << nBlocks << " (MPI ranks: " << setupBfs.getNumberOfProcesses() << ")\n";
   for (uint_t l = 0; l <= cfg.refinementLevels; ++l)
   {
      const uint_t nb = setupBfs.getNumberOfBlocks(l);
      const double mCells = double(nb) * double(cellsPerBlk) * 1.0e-6;
      oss << "    Level " << l << " (dx=" << cfg.dx_mm[l] * real_c(1e3) << " um): " << nb
          << " blocks (" << mCells << " M cells)\n";
   }
   oss << "  Total active cells:   " << (double(totalCells) * 1.0e-6) << " M  (vs uniform finest: "
       << (double(uniformFineCells) * 1.0e-6) << " M, reduction = "
       << (double(uniformFineCells) / std::max(1.0, double(totalCells))) << "x)\n"
       << "  Est. GPU VRAM (w/GL): " << vramGB << " GB total ("
       << (vramGB / double(std::max(uint_t{ 1 }, setupBfs.getNumberOfProcesses()))) << " GB/GPU)\n"
       << "====================================================================";
   WALBERLA_LOG_INFO_ON_ROOT(oss.str());
}

int run(int argc, char** argv)
{
   Environment env(argc, argv);
   if (!env.config())
   {
      WALBERLA_ABORT("Usage: " << argv[0] << " <config.prm>");
   }
   mpi::MPIManager::instance()->useWorldComm();

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   gpu::selectDeviceBasedOnMpiRank();
#endif

   BarbConfig cfg;
   cfg.parseAndCompute(*env.config());
   cfg.logSummaryOnRoot();

   WALBERLA_ROOT_SECTION()
   {
      std::filesystem::create_directories(cfg.outputDir);
   }
   WALBERLA_MPI_WORLD_BARRIER();

   // 1. Load STL & build DistanceOctree
   auto octree = loadBarbMeshAndOctree(cfg.meshFile);

   // 2. Construct octree BlockForest
   const uint_t numProcs = uint_c(mpi::MPIManager::instance()->numProcesses());
   const AABB domainAABB(real_c(0.0), real_c(0.0), real_c(0.0), cfg.Lx_mm, cfg.Ly_mm, cfg.Lz_mm);

   SetupBlockForest setupBfs;
   if (cfg.refinementLevels > 0u)
   {
      BarbRefinementSelection refinementSelector(octree, cfg);
      setupBfs.addRefinementSelectionFunction(std::function< void(SetupBlockForest&) >(refinementSelector));
   }
   if (cfg.excludeInteriorBlocks)
   {
      const real_t dxFinest = cfg.dx_mm[cfg.refinementLevels];
      setupBfs.addBlockExclusionFunction(mesh::makeExcludeMeshInteriorRefinement(octree, dxFinest));
   }
   setupBfs.addWorkloadMemorySUIDAssignmentFunction(levelWeightedWorkloadAndMemory);
   setupBfs.init(domainAABB, cfg.rootBlocks[0], cfg.rootBlocks[1], cfg.rootBlocks[2], true, true, true);
   setupBfs.balanceLoad(blockforest::StaticLevelwiseCurveBalanceWeighted(), numProcs);

   logSetupBlockForestStats(setupBfs, cfg);

   if (cfg.writeSetupForestAndReturn)
   {
      WALBERLA_ROOT_SECTION()
      {
         setupBfs.writeVTKOutput(cfg.outputDir + "/SetupBlockForest");
      }
      WALBERLA_LOG_INFO_ON_ROOT("Dry-run complete (writeSetupForestAndReturn = true). Exiting.");
      return EXIT_SUCCESS;
   }

   auto forest = std::make_shared< BlockForest >(uint_c(MPIManager::instance()->worldRank()), setupBfs);
   auto blocks = std::make_shared< StructuredBlockForest >(
      forest, cfg.cellsPerBlock[0], cfg.cellsPerBlock[1], cfg.cellsPerBlock[2]);
   blocks->createCellBoundingBoxes();

   // 3. Allocate fields (CPU + GPU)
   const StorageSpecification_T storageSpec;
#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   auto pdfAlloc = make_shared< gpu::HostFieldAllocator< PdfField_T::value_type > >();
   auto scalarAlloc = make_shared< gpu::HostFieldAllocator< ScalarField_T::value_type > >();
   auto vecAlloc = make_shared< gpu::HostFieldAllocator< VelocityField_T::value_type > >();

   const BlockDataID pdfFieldCpuId =
      lbm_generated::addPdfFieldToStorage(blocks, "pdfs", storageSpec, FieldGhostLayer, field::fzyx, pdfAlloc);
   const BlockDataID omegaFieldCpuId =
      field::addToStorage< OmegaField_T >(blocks, "omegaField", real_c(0.0), field::fzyx, FieldGhostLayer, scalarAlloc);
   const BlockDataID fzFieldCpuId =
      field::addToStorage< ForceField_T >(blocks, "fzField", real_c(0.0), field::fzyx, FieldGhostLayer, scalarAlloc);
   const BlockDataID densityFieldCpuId =
      field::addToStorage< ScalarField_T >(blocks, "density", real_c(1.0), field::fzyx, FieldGhostLayer, scalarAlloc);
   const BlockDataID velocityFieldCpuId =
      field::addToStorage< VelocityField_T >(blocks, "velocity", real_c(0.0), field::fzyx, FieldGhostLayer, vecAlloc);
   const BlockDataID flagFieldId = field::addFlagFieldToStorage< FlagField_T >(blocks, "flagField", FlagGhostLayer);
#else
   const BlockDataID pdfFieldCpuId =
      lbm_generated::addPdfFieldToStorage(blocks, "pdfs", storageSpec, FieldGhostLayer, field::fzyx);
   const BlockDataID omegaFieldCpuId =
      field::addToStorage< OmegaField_T >(blocks, "omegaField", real_c(0.0), field::fzyx, FieldGhostLayer);
   const BlockDataID fzFieldCpuId =
      field::addToStorage< ForceField_T >(blocks, "fzField", real_c(0.0), field::fzyx, FieldGhostLayer);
   const BlockDataID densityFieldCpuId =
      field::addToStorage< ScalarField_T >(blocks, "density", real_c(1.0), field::fzyx, FieldGhostLayer);
   const BlockDataID velocityFieldCpuId =
      field::addToStorage< VelocityField_T >(blocks, "velocity", real_c(0.0), field::fzyx, FieldGhostLayer);
   const BlockDataID flagFieldId = field::addFlagFieldToStorage< FlagField_T >(blocks, "flagField", FlagGhostLayer);
#endif

   // Populate per-level omegaField and fzField on CPU (including ghost layers)
   for (auto& block : *blocks)
   {
      const uint_t level = blocks->getLevel(block);
      auto* omegaField = block.getData< OmegaField_T >(omegaFieldCpuId);
      auto* fzField = block.getData< ForceField_T >(fzFieldCpuId);
      omegaField->setWithGhostLayer(OmegaField_T::value_type(cfg.omega[level]));
      fzField->setWithGhostLayer(ForceField_T::value_type(cfg.fz_lb[level]));
   }

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   const BlockDataID pdfFieldGpuId =
      lbm_generated::addGPUPdfFieldToStorage< PdfField_T >(blocks, pdfFieldCpuId, storageSpec, "pdfs_GPU", true);
   const BlockDataID omegaFieldGpuId =
      gpu::addGPUFieldToStorage< OmegaField_T >(blocks, omegaFieldCpuId, "omegaField_GPU", true);
   const BlockDataID fzFieldGpuId =
      gpu::addGPUFieldToStorage< ForceField_T >(blocks, fzFieldCpuId, "fzField_GPU", true);
   const BlockDataID densityFieldGpuId =
      gpu::addGPUFieldToStorage< ScalarField_T >(blocks, densityFieldCpuId, "density_GPU", true);
   const BlockDataID velocityFieldGpuId =
      gpu::addGPUFieldToStorage< VelocityField_T >(blocks, velocityFieldCpuId, "velocity_GPU", true);
   WALBERLA_GPU_CHECK(gpuDeviceSynchronize());
   WALBERLA_GPU_CHECK(gpuPeekAtLastError());
#endif

   // 4. Voxelize STL into FlagField across refinement levels using hierarchical CellInterval subdivision
   WALBERLA_LOG_INFO_ON_ROOT("Voxelizing STL geometry into FlagField...");
   const Vector3< real_t > domainSize(cfg.Lx_mm, cfg.Ly_mm, cfg.Lz_mm);
   PeriodicMeshDistance periodicDist{ octree, domainSize };

   const FlagUID activeObstacleUID = (cfg.obstacleBC == "NoSlipBouzidi") ? NoSlipBouzidiFlagUID() : NoSlipFlagUID();
   for (auto& block : *blocks)
   {
      auto* flagField = block.getData< FlagField_T >(flagFieldId);
      if (!flagField->flagExists(NoSlipFlagUID())) flagField->registerFlag(NoSlipFlagUID());
      if (!flagField->flagExists(NoSlipBouzidiFlagUID())) flagField->registerFlag(NoSlipBouzidiFlagUID());
   }

   mesh::BoundarySetup boundarySetup(blocks, periodicDist, FlagGhostLayer, cfg.useRefinementCorrection);
   boundarySetup.setFlag< FlagField_T >(flagFieldId, activeObstacleUID, mesh::BoundarySetup::INSIDE);
   geometry::setNonBoundaryCellsToDomain< FlagField_T >(*blocks, flagFieldId, FluidFlagUID());
   WALBERLA_MPI_WORLD_BARRIER();

   // Multi-level voxelized solid volume check vs CAD
   double localSolidVol_mm3 = 0.0;
   for (auto& block : *blocks)
   {
      const uint_t level = blocks->getLevel(block);
      const double cellVol_mm3 = std::pow(double(cfg.dx_mm[level]), 3.0);
      const auto* flagField = block.getData< FlagField_T >(flagFieldId);
      const auto obsFlag = flagField->getFlag(activeObstacleUID);
      WALBERLA_FOR_ALL_CELLS_XYZ(flagField, {
         if (flagField->isFlagSet(x, y, z, obsFlag)) localSolidVol_mm3 += cellVol_mm3;
      })
   }
   mpi::allReduceInplace(localSolidVol_mm3, mpi::SUM);
   const double volDiffPct = 100.0 * (localSolidVol_mm3 / double(cfg.cadSolidVolume_mm3) - 1.0);
   WALBERLA_LOG_INFO_ON_ROOT("Voxelized solid volume = " << localSolidVol_mm3 << " mm^3 vs CAD "
                                                         << cfg.cadSolidVolume_mm3 << " mm^3 (diff = "
                                                         << volDiffPct << " %)");

   lbm::BlockForestEvaluation< FlagField_T >(blocks, flagFieldId, FluidFlagUID()).logInfoOnRoot();

   // 5. SweepCollection, BoundaryCollection, and Non-Uniform Communication
   const Cell innerOuterSplit(
      cell_idx_c(cfg.innerOuterSplit[0]), cell_idx_c(cfg.innerOuterSplit[1]), cell_idx_c(cfg.innerOuterSplit[2]));

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   // Field order in BarbMicroAMRSweepCollection: fzField, omegaField, pdfs, density, velocity
   SweepCollection_T sweepCollection(
      blocks, fzFieldGpuId, omegaFieldGpuId, pdfFieldGpuId, densityFieldGpuId, velocityFieldGpuId, innerOuterSplit);
#else
   SweepCollection_T sweepCollection(
      blocks, fzFieldCpuId, omegaFieldCpuId, pdfFieldCpuId, densityFieldCpuId, velocityFieldCpuId, innerOuterSplit);
#endif

   for (auto& block : *blocks)
   {
      sweepCollection.initialise(&block, cell_idx_c(1));
   }

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   WALBERLA_GPU_CHECK(gpuDeviceSynchronize());
   sweepCollection.initialiseBlockPointer();
#endif

   PeriodicBouzidiWallDistance bouzidiDist(octree, domainSize);
   std::function< real_t(const Cell&, const Cell&, const shared_ptr< StructuredBlockForest >&, IBlock&) >
      wallDistanceFunctor = bouzidiDist;

   // Suppress per-link Bouzidi INFO warnings on 1-voxel coarse gaps during boundary index setup
   const auto prevStreamLogLevel = logging::Logging::instance()->getStreamLogLevel();
   const auto prevFileLogLevel = logging::Logging::instance()->getFileLogLevel();
   logging::Logging::instance()->setLogLevel(logging::Logging::WARNING);
#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   BoundaryCollection_T boundaryCollection(blocks, flagFieldId, pdfFieldGpuId, FluidFlagUID(), wallDistanceFunctor);
#else
   BoundaryCollection_T boundaryCollection(blocks, flagFieldId, pdfFieldCpuId, FluidFlagUID(), wallDistanceFunctor);
#endif
   logging::Logging::instance()->setStreamLogLevel(prevStreamLogLevel);
   logging::Logging::instance()->setFileLogLevel(prevFileLogLevel);

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   auto nonUniformCommunication =
      std::make_shared< NonUniformGPUScheme< LBMCommunicationStencil_T > >(blocks, cfg.gpuEnabledMPI);
   auto nonUniformPackInfo = lbm_generated::setupNonuniformGPUPdfCommunication< GPUPdfField_T >(blocks, pdfFieldGpuId);
   nonUniformCommunication->addPackInfo(nonUniformPackInfo);
   WALBERLA_GPU_CHECK(gpuDeviceSynchronize());
   WALBERLA_GPU_CHECK(gpuPeekAtLastError());
#else
   auto nonUniformCommunication =
      std::make_shared< NonUniformBufferedScheme< LBMCommunicationStencil_T > >(blocks);
   auto nonUniformPackInfo = lbm_generated::setupNonuniformPdfCommunication< PdfField_T >(blocks, pdfFieldCpuId);
   nonUniformCommunication->addPackInfo(nonUniformPackInfo);
#endif

   // 6. Timeloop with BasicRecursiveTimeStep(GPU)
   SweepTimeloop timeloop(blocks->getBlockStorage(), cfg.maxCoarseSteps);
#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   int streamHighPriority = 0;
   int streamLowPriority = 0;
   WALBERLA_GPU_CHECK(gpuDeviceGetStreamPriorityRange(&streamLowPriority, &streamHighPriority));
   sweepCollection.setOuterPriority(streamHighPriority);

   lbm_generated::BasicRecursiveTimeStepGPU< GPUPdfField_T, SweepCollection_T, BoundaryCollection_T > lbmTimeStep(
      blocks, pdfFieldGpuId, sweepCollection, boundaryCollection, nonUniformCommunication, nonUniformPackInfo);
   lbmTimeStep.addRefinementToTimeLoop(timeloop, uint_c(0));
#else
   lbm_generated::BasicRecursiveTimeStep< PdfField_T, SweepCollection_T, BoundaryCollection_T > lbmTimeStep(
      blocks, pdfFieldCpuId, sweepCollection, boundaryCollection, nonUniformCommunication, nonUniformPackInfo);
   lbmTimeStep.addRefinementToTimeLoop(timeloop, uint_c(0));
#endif

   // 7. VTK Output setup
   shared_ptr< vtk::VTKOutput > vtkOutput;
   if (cfg.vtkWriteFrequency > 0u || cfg.writeFinalVTK)
   {
      const uint_t freq = (cfg.vtkWriteFrequency > 0u) ? cfg.vtkWriteFrequency : (cfg.maxCoarseSteps + 1u);
      vtkOutput = vtk::createVTKOutput_BlockData(
         *blocks, "barb_field", freq, uint_t{ 0 }, false, cfg.outputDir + "/vtk_out", "simulation_step",
         false, true, true, false, uint_t{ 0 }, true, false);

      vtkOutput->addBeforeFunction([&]() {
         for (auto& block : *blocks)
         {
            sweepCollection.calculateMacroscopicParameters(&block);
         }
#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
         gpu::fieldCpy< VelocityField_T, gpu::GPUField< VelocityField_T::value_type > >(
            blocks, velocityFieldCpuId, velocityFieldGpuId);
         gpu::fieldCpy< ScalarField_T, gpu::GPUField< ScalarField_T::value_type > >(
            blocks, densityFieldCpuId, densityFieldGpuId);
         WALBERLA_GPU_CHECK(gpuDeviceSynchronize());
#endif
      });

      field::FlagFieldCellFilter< FlagField_T > fluidFilter(flagFieldId);
      fluidFilter.addFlag(FluidFlagUID());
      vtkOutput->addCellInclusionFilter(fluidFilter);

      vtkOutput->addCellDataWriter(
         make_shared< field::VTKWriter< VelocityField_T, float32 > >(velocityFieldCpuId, "velocity"));
      vtkOutput->addCellDataWriter(
         make_shared< field::VTKWriter< ScalarField_T, float32 > >(densityFieldCpuId, "density"));
      vtkOutput->addCellDataWriter(
         make_shared< field::VTKWriter< FlagField_T > >(flagFieldId, "flag"));

      if (cfg.vtkWriteFrequency > 0u)
      {
         timeloop.addFuncAfterTimeStep(vtk::writeFiles(vtkOutput), "VTK Output");
      }
      if (cfg.writeDomainVTK)
      {
         vtk::writeDomainDecomposition(blocks, "domain_decomposition", cfg.outputDir + "/vtk_out", "mesh", true, true, 0);
      }
   }

   // 8. Convergence & permeability monitor (matches FluidX3D barbs_results.csv / convergence.dat)
   const real_t zBelow_mm = real_c(0.5) * cfg.solidZMin_mm;
   const real_t zMid_mm = real_c(0.5) * (cfg.solidZMin_mm + cfg.solidZMax_mm);
   const real_t zAbove_mm = real_c(0.5) * (cfg.solidZMax_mm + cfg.Lz_mm);
   const double area_m2 = double(cfg.Lx_mm) * double(cfg.Ly_mm) * 1.0e-6;
   const double layer_t_m = double(cfg.solidZMax_mm - cfg.solidZMin_mm) * 1.0e-3;
   const double mu_si = double(cfg.rho_si) * double(cfg.nu_si);

   std::ofstream convFile;
   WALBERLA_ROOT_SECTION()
   {
      convFile.open(cfg.outputDir + "/convergence.dat", std::ios::out | std::ios::trunc);
      convFile << "# coarse_step t_us Q_mm3_s U_sup_m_s K_layer_um2 dQ_over_Q Q_above_over_below Q_mid_over_below\n"
               << std::flush;
   }

   double Q_old = 0.0;
   double Q_below = 0.0;
   double Q_mid = 0.0;
   double Q_above = 0.0;
   double relChange = 1.0;
   bool hasConverged = false;
   uint_t completedSteps = 0u;

   timeloop.addFuncAfterTimeStep([&]() {
      completedSteps = timeloop.getCurrentTimeStep() + 1u;
      if (completedSteps % cfg.checkIntervalCoarseSteps != 0u) return;

#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
      WALBERLA_GPU_CHECK(gpuDeviceSynchronize());
#endif
      for (auto& block : *blocks)
      {
         sweepCollection.calculateMacroscopicParameters(&block);
      }
#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
      gpu::fieldCpy< VelocityField_T, gpu::GPUField< VelocityField_T::value_type > >(
         blocks, velocityFieldCpuId, velocityFieldGpuId);
      WALBERLA_GPU_CHECK(gpuDeviceSynchronize());
#endif

      Q_below = integratePlaneFlowRateSI(blocks, velocityFieldCpuId, flagFieldId, FluidFlagUID(), cfg, zBelow_mm);
      Q_mid = integratePlaneFlowRateSI(blocks, velocityFieldCpuId, flagFieldId, FluidFlagUID(), cfg, zMid_mm);
      Q_above = integratePlaneFlowRateSI(blocks, velocityFieldCpuId, flagFieldId, FluidFlagUID(), cfg, zAbove_mm);

      relChange = (std::abs(Q_old) > 0.0 && std::abs(Q_below) > 0.0) ? std::abs(Q_below - Q_old) / std::abs(Q_below) : 1.0;
      Q_old = Q_below;

      const double U_sup = Q_below / area_m2;
      const double K_um2 = (mu_si * U_sup * layer_t_m / double(cfg.dP_Pa)) * 1.0e12;
      const double rAbove = (std::abs(Q_below) > 0.0) ? (Q_above / Q_below) : 0.0;
      const double rMid = (std::abs(Q_below) > 0.0) ? (Q_mid / Q_below) : 0.0;
      const double t_us = double(completedSteps) * double(cfg.dt0_si) * 1.0e6;

      WALBERLA_ROOT_SECTION()
      {
         convFile << completedSteps << " " << t_us << " " << (Q_below * 1.0e9) << " " << U_sup << " " << K_um2
                  << " " << relChange << " " << rAbove << " " << rMid << "\n"
                  << std::flush;
      }

      WALBERLA_LOG_INFO_ON_ROOT("Step " << completedSteps << " (t = " << t_us << " us): U_sup = " << U_sup
                                        << " m/s, K_layer = " << K_um2 << " um^2, dQ/Q = " << relChange
                                        << ", Q_above/Q_below = " << rAbove << ", Q_mid/Q_below = " << rMid);

      const bool continuityOK = (std::abs(rAbove - 1.0) < double(cfg.continuityTol)) &&
                                (std::abs(rMid - 1.0) < double(cfg.continuityTol));
      if (completedSteps >= cfg.minCoarseSteps && relChange < double(cfg.convTol) && continuityOK)
      {
         hasConverged = true;
         timeloop.synchronizedStop(true);
      }
   }, "Convergence Monitor");

   if (cfg.remainingTimeLoggerFrequency > real_c(0.0))
   {
      timeloop.addFuncAfterTimeStep(
         timing::RemainingTimeLogger(cfg.maxCoarseSteps, cfg.remainingTimeLoggerFrequency), "Remaining Time Logger");
   }

   // 9. Run Simulation
   WcTimer simTimer;
   WcTimingPool timingPool;
   WALBERLA_LOG_INFO_ON_ROOT("Starting BarbMicroAMR simulation...");
   simTimer.start();
   timeloop.run(timingPool);
#if defined(WALBERLA_BUILD_WITH_GPU_SUPPORT)
   WALBERLA_GPU_CHECK(gpuDeviceSynchronize());
#endif
   simTimer.end();
   const double wallSeconds = simTimer.max();

   if (cfg.writeFinalVTK && vtkOutput)
   {
      vtkOutput->forceWriteNextStep();
      vtkOutput->write();
   }

   // 10. Final summary & CSV output
   const double U_sup_final = Q_below / area_m2;
   const double K_final_m2 = mu_si * U_sup_final * layer_t_m / double(cfg.dP_Pa);
   const double dP_over_tU = (std::abs(U_sup_final) > 0.0) ? (double(cfg.dP_Pa) / (layer_t_m * U_sup_final)) : 0.0;
   const double rAbove = (std::abs(Q_below) > 0.0) ? (Q_above / Q_below) : 0.0;
   const double rMid = (std::abs(Q_below) > 0.0) ? (Q_mid / Q_below) : 0.0;

   WALBERLA_LOG_INFO_ON_ROOT("FINAL RESULT (" << (hasConverged ? "CONVERGED" : "MAX_STEPS") << " at coarse step "
                                              << completedSteps << ", wall = " << wallSeconds << " s): Q = "
                                              << (Q_below * 1.0e9) << " mm^3/s, U_sup = " << U_sup_final
                                              << " m/s, K_layer = " << (K_final_m2 * 1.0e12)
                                              << " um^2, dP/(t*U) = " << dP_over_tU << " kg/(m^3*s)");

   WALBERLA_ROOT_SECTION()
   {
      if (convFile.is_open()) convFile.close();
      const std::string csvPath = cfg.outputDir + "/barbs_results.csv";
      const bool exists = std::filesystem::exists(csvPath);
      std::ofstream csvFile(csvPath, std::ios::out | std::ios::app);
      if (!exists)
      {
         csvFile << "dx_coarse_um,dx_finest_um,levels,obstacle_bc,tau_finest,dP_Pa,coarse_steps,converged,"
                 << "Q_m3_s,U_sup_m_s,Q_above_over_below,Q_mid_over_below,K_layer_m2,dP_over_tU,wall_s\n";
      }
      csvFile << (cfg.dx_mm[0] * 1.0e3) << "," << (cfg.dx_mm[cfg.refinementLevels] * 1.0e3) << ","
              << (cfg.refinementLevels + 1u) << "," << cfg.obstacleBC << "," << cfg.tauFinest << ","
              << cfg.dP_Pa << "," << completedSteps << "," << (hasConverged ? 1 : 0) << "," << Q_below << ","
              << U_sup_final << "," << rAbove << "," << rMid << "," << K_final_m2 << "," << dP_over_tU << ","
              << wallSeconds << "\n";
      csvFile.close();
   }

   lbm_generated::PerformanceEvaluation< FlagField_T > const perf(blocks, flagFieldId, FluidFlagUID());
   perf.logResultOnRoot(completedSteps, wallSeconds);
   timingPool.unifyRegisteredTimersAcrossProcesses();
   timingPool.logResultOnRoot(timing::REDUCE_TOTAL, true);

   return EXIT_SUCCESS;
}

} // namespace barb_amr

int main(int argc, char** argv)
{
   return barb_amr::run(argc, argv);
}
