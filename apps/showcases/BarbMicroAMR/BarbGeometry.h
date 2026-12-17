//======================================================================================================================
//
//  BarbMicroAMR — STL loading, DistanceOctree, 3D surface-hugging refinement, and periodic Bouzidi wall distance
//
//======================================================================================================================

#pragma once

#include "BarbSetup.h"

#include "blockforest/SetupBlock.h"
#include "blockforest/SetupBlockForest.h"
#include "blockforest/StructuredBlockForest.h"

#include "core/DataTypes.h"
#include "core/cell/Cell.h"
#include "core/logging/Logging.h"
#include "core/math/AABB.h"
#include "core/math/Vector3.h"
#include "core/mpi/MPIManager.h"
#include "core/mpi/Reduce.h"

#include "mesh_common/DistanceComputations.h"
#include "mesh_common/MatrixVectorOperations.h"
#include "mesh_common/MeshIO.h"
#include "mesh_common/MeshOperations.h"
#include "mesh_common/TriangleMeshes.h"
#include "mesh_common/distance_octree/DistanceOctree.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <vector>

namespace barb_amr
{

using namespace walberla;
using Mesh_T           = mesh::TriangleMesh;
using TriangleDist_T   = mesh::TriangleDistance< Mesh_T >;
using DistanceOctree_T = mesh::DistanceOctree< Mesh_T >;

inline Vector3< real_t > wrapToPeriodicBox(const Vector3< real_t >& p, const Vector3< real_t >& boxSize)
{
   Vector3< real_t > wrapped(p);
   for (uint_t d = 0; d < 3; ++d)
   {
      real_t v = std::fmod(wrapped[d], boxSize[d]);
      if (v < real_c(0.0)) v += boxSize[d];
      wrapped[d] = v;
   }
   return wrapped;
}

inline bool isInsideBox(const Vector3< real_t >& p, const Vector3< real_t >& boxSize)
{
   return p[0] >= real_c(0.0) && p[0] <= boxSize[0] &&
          p[1] >= real_c(0.0) && p[1] <= boxSize[1] &&
          p[2] >= real_c(0.0) && p[2] <= boxSize[2];
}

// Signed squared distance wrapper (< 0 inside solid mesh, > 0 outside in fluid)
struct PeriodicMeshDistance
{
   shared_ptr< DistanceOctree_T > octree;
   Vector3< real_t > domainSize;

   real_t operator()(const Vector3< real_t >& p) const
   {
      const auto pw = wrapToPeriodicBox(p, domainSize);
      return real_c(octree->sqSignedDistance(mesh::toOpenMesh(pw)));
   }
};

// Sub-voxel wall-distance callback q = |x_f - x_w| / |x_f - x_b| in (0, 1] for NoSlipLinearBouzidi.
// Uses exact ray-triangle intersection inside the domain, with periodic-aware bisection fallback
// across periodic seams or grazing triangles so q is always valid in [1e-4, 1.0].
class PeriodicBouzidiWallDistance
{
 public:
   PeriodicBouzidiWallDistance(const shared_ptr< DistanceOctree_T >& octree, const Vector3< real_t >& domainSize)
      : octree_(octree), domainSize_(domainSize)
   {}

   real_t operator()(const Cell& fluid, const Cell& boundary,
                     const shared_ptr< StructuredBlockForest >& blocks, IBlock& block) const
   {
      const uint_t level = blocks->getLevel(block);

      Cell fluidGlobal;
      blocks->transformBlockLocalToGlobalCell(fluidGlobal, block, fluid);
      const Vector3< real_t > fluidCC = blocks->getCellCenter(fluidGlobal, level);

      Cell boundaryGlobal;
      blocks->transformBlockLocalToGlobalCell(boundaryGlobal, block, boundary);
      const Vector3< real_t > boundaryCC = blocks->getCellCenter(boundaryGlobal, level);

      const Vector3< real_t > delta = boundaryCC - fluidCC;
      const real_t rayLength = delta.length();
      if (rayLength <= real_c(0.0)) return real_c(0.5);

      // Fast exact Möller-Trumbore ray query when both cell centers stay within the non-wrapped box
      if (isInsideBox(fluidCC, domainSize_) && isInsideBox(boundaryCC, domainSize_))
      {
         const typename Mesh_T::Point rayOrigin(
            numeric_cast< typename Mesh_T::Scalar >(fluidCC[0]),
            numeric_cast< typename Mesh_T::Scalar >(fluidCC[1]),
            numeric_cast< typename Mesh_T::Scalar >(fluidCC[2]));
         typename Mesh_T::Point rayDir(
            numeric_cast< typename Mesh_T::Scalar >(delta[0]),
            numeric_cast< typename Mesh_T::Scalar >(delta[1]),
            numeric_cast< typename Mesh_T::Scalar >(delta[2]));
         rayDir.normalize();

         const real_t hitDist = real_c(octree_->getRayDistanceToMeshObject(rayOrigin, rayDir));
         if (hitDist > real_c(0.0) && hitDist <= rayLength)
         {
            return std::clamp(hitDist / rayLength, real_c(1.0e-4), real_c(1.0));
         }
      }

      // Fast signed-distance linear interpolation fallback (2 octree queries instead of 16-step bisection)
      const auto evalSqSigned = [&](const Vector3< real_t >& p) -> real_t {
         const Vector3< real_t > pw = wrapToPeriodicBox(p, domainSize_);
         return real_c(octree_->sqSignedDistance(mesh::toOpenMesh(pw)));
      };

      const real_t d0 = evalSqSigned(fluidCC);
      const real_t d1 = evalSqSigned(boundaryCC);
      if (d0 >= real_c(0.0) && d1 <= real_c(0.0))
      {
         const real_t distFluid = std::sqrt(d0);
         const real_t distSolid = std::sqrt(-d1);
         const real_t denom = distFluid + distSolid;
         if (denom > real_c(0.0))
         {
            return std::clamp(distFluid / denom, real_c(1.0e-4), real_c(1.0));
         }
      }

      // Safe halfway fallback if corner/thin-sheet signs do not bracket
      return real_c(0.5);
   }

 private:
   shared_ptr< DistanceOctree_T > octree_;
   Vector3< real_t > domainSize_;
};

// 3D octree refinement selection around STL surfaces, optionally focusing highest level
// on the thin barbule layers [barbuleFocusZMin_mm, barbuleFocusZMax_mm].
class BarbRefinementSelection
{
 public:
   BarbRefinementSelection(const shared_ptr< DistanceOctree_T >& octree, const BarbConfig& cfg)
      : octree_(octree),
        maxLevel_(cfg.refinementLevels),
        surfaceDist_(cfg.surfaceRefinementDistance_mm),
        focusZMin_(cfg.barbuleFocusZMin_mm),
        focusZMax_(cfg.barbuleFocusZMax_mm),
        ramusMaxLevel_(cfg.refinementLevels > cfg.ramusMaxLevelOffset
                          ? cfg.refinementLevels - cfg.ramusMaxLevelOffset
                          : uint_t{ 0 })
   {}

   void operator()(SetupBlockForest& forest) const
   {
      if (maxLevel_ == 0u) return;

      std::vector< blockforest::SetupBlock* > blocks;
      forest.getBlocks(blocks);

      const uint_t numBlocks = uint_c(blocks.size());
      const uint_t numProcesses = uint_c(MPIManager::instance()->numProcesses());
      const uint_t chunkSize = uint_c(std::ceil(real_c(numBlocks) / real_c(numProcesses)));
      const uint_t rank = uint_c(MPIManager::instance()->rank());
      const size_t chunkBegin = rank * chunkSize;
      const size_t chunkEnd = std::min((rank + 1u) * chunkSize, size_t(numBlocks));

      std::vector< size_t > shuffle(numBlocks);
      for (size_t i = 0; i < numBlocks; ++i) shuffle[i] = i;
      std::mt19937 g(42);
      std::shuffle(shuffle.begin(), shuffle.end(), g);

      std::vector< uint8_t > refine(numBlocks, uint8_t{ 0 });

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
      for (int i = int_c(chunkBegin); i < int_c(chunkEnd); ++i)
      {
         const size_t idx = shuffle[size_t(i)];
         const blockforest::SetupBlock* blk = blocks[idx];
         const uint_t blkLevel = blk->getLevel();
         const AABB& aabb = blk->getAABB();

         const bool inBarbuleFocus = (aabb.zMax() >= focusZMin_) && (aabb.zMin() <= focusZMax_);
         const uint_t targetLevel = inBarbuleFocus ? maxLevel_ : ramusMaxLevel_;
         if (blkLevel >= targetLevel) continue;

         // Expand query band slightly on coarser levels so transition buffer stays clear of solid walls
         const real_t levelDist = surfaceDist_ * real_c(uint_t{ 1 } << (targetLevel - blkLevel - 1u));
         const real_t maxErr = std::max(real_c(1e-4), levelDist * real_c(0.1));
         const std::optional< bool > intersects =
            mesh::intersectsSurface(*octree_, aabb, maxErr, levelDist);
         if (!intersects || intersects.value())
         {
            refine[idx] = uint8_t{ 1 };
         }
      }

      mpi::allReduceInplace(refine, mpi::LOGICAL_OR);

      for (size_t i = 0; i < blocks.size(); ++i)
      {
         blocks[i]->setMarker(refine[i] == uint8_t{ 1 });
      }
   }

 private:
   shared_ptr< DistanceOctree_T > octree_;
   uint_t maxLevel_;
   real_t surfaceDist_;
   real_t focusZMin_;
   real_t focusZMax_;
   uint_t ramusMaxLevel_;
};

// Account for recursive sub-cycling work (2^level) during load balancing.
inline void levelWeightedWorkloadAndMemory(blockforest::SetupBlockForest& forest)
{
   for (auto& block : forest)
   {
      const blockforest::workload_t w = blockforest::workload_c(uint_t{ 1 } << block.getLevel());
      block.setWorkload(w);
      block.setMemory(blockforest::memory_c(1));
   }
}

inline bool isBinarySTLFile(const std::string& meshFile)
{
   std::error_code ec;
   const auto fsize = std::filesystem::file_size(meshFile, ec);
   if (ec || fsize < 84u || ((fsize - 84u) % 50u) != 0u) return false;

   std::ifstream ifs(meshFile, std::ios::binary);
   if (!ifs) return false;
   ifs.seekg(80, std::ios::beg);
   std::uint32_t triCount = 0;
   ifs.read(reinterpret_cast< char* >(&triCount), sizeof(triCount));
   return ifs.good() && (std::uint64_t(84u) + std::uint64_t(triCount) * 50u == fsize);
}

inline shared_ptr< DistanceOctree_T > loadBarbMeshAndOctree(const std::string& meshFile)
{
   auto mesh = make_shared< Mesh_T >();
   bool isBinary = false;
   WALBERLA_ROOT_SECTION()
   {
      isBinary = isBinarySTLFile(meshFile);
   }
   mpi::broadcastObject(isBinary);

   WALBERLA_LOG_INFO_ON_ROOT("Loading STL mesh: " << meshFile << (isBinary ? " (binary)" : " (ascii)"));
   mesh::readAndBroadcast(meshFile, *mesh, isBinary);

   const auto meshAABB = mesh::computeAABB(*mesh);
   WALBERLA_LOG_INFO_ON_ROOT("STL loaded: " << mesh->n_faces() << " triangles, AABB = " << meshAABB);

   WALBERLA_LOG_INFO_ON_ROOT("Building TriangleDistance & DistanceOctree...");
   auto triDist = make_shared< TriangleDist_T >(mesh);
   auto octree = make_shared< DistanceOctree_T >(triDist);
   WALBERLA_LOG_INFO_ON_ROOT("DistanceOctree built (height = " << octree->height() << ").");
   return octree;
}

} // namespace barb_amr
