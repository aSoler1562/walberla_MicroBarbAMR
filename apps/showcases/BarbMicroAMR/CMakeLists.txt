waLBerla_link_files_to_builddir( "*.prm" )
waLBerla_link_files_to_builddir( "*.py" )
waLBerla_link_files_to_builddir( "stl" )

waLBerla_generate_target_from_python(
    NAME BarbMicroAMRCodeGen
    FILE BarbMicroAMR.py
    OUT_FILES BarbMicroAMRStorageSpecification.h
              BarbMicroAMRStorageSpecification.${CODEGEN_FILE_SUFFIX}
              BarbMicroAMRSweepCollection.h
              BarbMicroAMRSweepCollection.${CODEGEN_FILE_SUFFIX}
              NoSlip.h
              NoSlip.${CODEGEN_FILE_SUFFIX}
              NoSlipBouzidi.h
              NoSlipBouzidi.${CODEGEN_FILE_SUFFIX}
              BarbMicroAMRBoundaryCollection.h
              BarbMicroAMRInfoHeader.h
)

set( BARBMICROAMR_DEPS
     walberla::blockforest
     walberla::boundary
     walberla::core
     walberla::domain_decomposition
     walberla::field
     walberla::geometry
     walberla::lbm
     walberla::lbm_generated
     walberla::mesh
     walberla::stencil
     walberla::timeloop
     walberla::vtk
     BarbMicroAMRCodeGen )

if( WALBERLA_BUILD_WITH_CUDA OR WALBERLA_BUILD_WITH_HIP )
   list( APPEND BARBMICROAMR_DEPS walberla::gpu )
endif()

add_executable( BarbMicroAMR BarbMicroAMR.cpp BarbGeometry.h BarbSetup.h )
target_link_libraries( BarbMicroAMR ${BARBMICROAMR_DEPS} )
