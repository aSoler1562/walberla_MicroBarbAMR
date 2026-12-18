import sympy as sp
import pystencils as ps

from lbmpy import ForceModel, LBMConfig, LBMOptimisation, LBStencil, Method, Stencil
from lbmpy.boundaries import NoSlip, NoSlipLinearBouzidi
from lbmpy.creationfunctions import create_lb_collision_rule
from pystencils.simp import insert_aliases, insert_constants

from pystencils_walberla import CodeGeneration, generate_info_header
from lbmpy_walberla import lbm_boundary_generator
from lbmpy_walberla.boundary_collection import generate_boundary_collection
from lbmpy_walberla.storage_specification import generate_lbm_storage_specification
from lbmpy_walberla.sweep_collection import generate_lbm_sweep_collection


with CodeGeneration() as ctx:
    target = ps.Target.GPU if ctx.gpu else ps.Target.CPU
    sweep_params = {"gpu_indexing_params": {"block_size": (128, 1, 1)}} if ctx.gpu else {}
    max_threads = 256 if ctx.gpu else None

    # Use FP64 when WALBERLA_DOUBLE_ACCURACY=ON (default in waLBerla; safe for small Stokes velocities/forces)
    # and FP32 when WALBERLA_DOUBLE_ACCURACY=OFF.
    dtype = "float64" if ctx.double_accuracy else "float32"
    pdf_dtype = dtype

    stencil = LBStencil(Stencil.D3Q19)
    streaming_pattern = "esopull"
    layout = "fzyx"

    # Symbolic fields.
    # NOTE on BarbMicroAMRSweepCollection constructor field order (determined by
    # pystencils_walberla/jinja_filters.py:generate_constructor_parameters):
    #   1) Fields in streamCollide (alphabetical): fzField, omegaField, pdfs
    #   2) Remaining fields in initialise / calculateMacroscopicParameters (alphabetical): density, velocity
    pdfs = ps.fields(f"pdfs({stencil.Q}): {pdf_dtype}[{stencil.D}D]", layout=layout)
    omega_field = ps.fields(f"omegaField(1): {dtype}[{stencil.D}D]", layout=layout)
    fz_field = ps.fields(f"fzField(1): {dtype}[{stencil.D}D]", layout=layout)

    density_field, velocity_field = ps.fields(
        f"density(1), velocity({stencil.D}): {dtype}[{stencil.D}D]", layout=layout
    )
    macroscopic_fields = {"density": density_field, "velocity": velocity_field}

    # TRT collision with exact magic parameter Lambda = 3/16:
    #   (1/omega_even - 1/2) * (1/omega_odd - 1/2) = 3/16
    # Matching FluidX3D (#define TRT), this eliminates viscosity-dependent bounce-back slip.
    # Per-block omegaField and fzField hold acoustically scaled values on each refinement level.
    omega_even = omega_field.center
    omega_odd = 1 / (sp.Rational(3, 16) / (1 / omega_even - sp.Rational(1, 2)) + sp.Rational(1, 2))

    lbm_config = LBMConfig(
        stencil=stencil,
        method=Method.TRT,
        relaxation_rates=[omega_even, omega_odd],
        compressible=True,
        zero_centered=True,
        force_model=ForceModel.GUO,
        force=(0, 0, fz_field.center),
        field_name="pdfs",
        streaming_pattern=streaming_pattern,
    )

    lbm_opt = LBMOptimisation(
        cse_global=False,
        cse_pdfs=False,
        field_layout=layout,
        symbolic_field=pdfs,
    )

    collision_rule = create_lb_collision_rule(lbm_config=lbm_config, lbm_optimisation=lbm_opt)
    collision_rule = insert_constants(collision_rule)
    collision_rule = insert_aliases(collision_rule)
    lb_method = collision_rule.method

    no_slip = lbm_boundary_generator(
        class_name="NoSlip",
        flag_uid="NoSlip",
        boundary_object=NoSlip(),
        field_data_type=pdf_dtype,
    )

    # Linear Bouzidi interpolated bounce-back: sub-voxel wall placement without omega dependence
    # across AMR levels, and automatic fallback to q = -1.0 bounce-back in 1-voxel gaps.
    no_slip_bouzidi = lbm_boundary_generator(
        class_name="NoSlipBouzidi",
        flag_uid="NoSlipBouzidi",
        boundary_object=NoSlipLinearBouzidi(data_type=dtype),
        field_data_type=pdf_dtype,
    )

    generate_lbm_storage_specification(
        ctx,
        "BarbMicroAMRStorageSpecification",
        lb_method,
        lbm_config,
        lbm_opt,
        nonuniform=True,
        target=target,
        data_type=pdf_dtype,
        cpu_openmp=ctx.openmp,
    )

    # refinement_scaling=None because omegaField and fzField carry per-level values directly.
    generate_lbm_sweep_collection(
        ctx,
        "BarbMicroAMRSweepCollection",
        collision_rule,
        lbm_config=lbm_config,
        lbm_optimisation=lbm_opt,
        refinement_scaling=None,
        macroscopic_fields=macroscopic_fields,
        target=target,
        data_type=dtype,
        cpu_openmp=ctx.openmp,
        max_threads=max_threads,
        set_pre_collision_pdfs=True,
        **sweep_params,
    )

    generate_boundary_collection(
        ctx,
        "BarbMicroAMRBoundaryCollection",
        boundary_generators=[no_slip, no_slip_bouzidi],
        lb_method=lb_method,
        field_name="pdfs",
        spatial_shape=None,
        streaming_pattern=streaming_pattern,
        target=target,
        layout=layout,
    )

    field_typedefs = {
        "VelocityField_T": velocity_field,
        "ScalarField_T": density_field,
        "ForceField_T": fz_field,
        "OmegaField_T": omega_field,
    }
    stencil_typedefs = {"Stencil_T": stencil}
    generate_info_header(
        ctx,
        "BarbMicroAMRInfoHeader",
        stencil_typedefs=stencil_typedefs,
        field_typedefs=field_typedefs,
    )
