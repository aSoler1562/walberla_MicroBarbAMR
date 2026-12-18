#!/bin/bash --login
# ==============================================================================
# CSF3 Build & Batch Submission Script for waLBerla BarbMicroAMR
#
# Modes:
#   build_gpu [CUDA_ARCH]            Build CUDA + OpenMesh + Codegen binary (default: "80;90" for A100+H200)
#   build_cpu                        Build CPU/MPI + OpenMesh + Codegen binary
#   dryrun    <CASE> [PRM]           Run 1-core CPU/GPU forest dry-run (blocks/VRAM)
#   gpuHNVL   <CASE> [PRM] [TIME]    Submit 1x H200 NVL 141GB job (8 CPU cores / 192GB host RAM)
#   gpuH_short <CASE> [PRM] [TIME]   Submit 1x H200 141GB short job (<= 1 day, 8 CPU cores)
#   gpuH      <CASE> [PRM] [TIME]    Submit 1x H200 141GB job (8 CPU cores / 192GB host RAM)
#   gpuA      <CASE> [PRM] [TIME]    Submit 1x A100 80GB job (8 CPU cores / 80GB host RAM)
#   gpuA_test <CASE> [PRM] [TIME]    Submit 1x A100 80GB 30-min test job (fast queue)
#   gpuA2     <CASE> [PRM] [TIME]    Submit 2x A100 80GB MPI job (16 CPU cores / 160GB host RAM)
#   gpuL      <CASE> [PRM] [TIME]    Submit 1x L40S 48GB job (8 CPU cores / 80GB host RAM)
#   gpuL_test <CASE> [PRM] [TIME]    Submit 1x L40S 48GB 30-min test job (fast queue)
#   cpu       <CASE> [PRM] [TIME] [CORES]  Submit multicore CPU MPI job
#
# Examples:
#   ./submit_walberla_csf3.sh build_gpu 80
#   ./submit_walberla_csf3.sh gpuA barb_0_5um barb_micro_0_5um.prm
#   ./submit_walberla_csf3.sh gpuA barb_0_25um barb_micro_0_25um.prm 08:00:00
# ==============================================================================

set -euo pipefail

MODE="${1:-help}"
ARG2="${2:-}"
ARG3="${3:-}"
ARG4="${4:-}"
ARG5="${5:-}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
WALBERLA_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"

if [[ -d "${HOME}/scratch" ]]; then
    SCRATCH_ROOT="$(cd "${HOME}/scratch" && pwd -P)"
elif [[ -d "/scratch/${USER}" ]]; then
    SCRATCH_ROOT="/scratch/${USER}"
else
    echo "Error: Could not locate ~/scratch or /scratch/${USER}."
    exit 1
fi

VENV_DIR="${SCRATCH_ROOT}/venvs/walberla_py312"
BUILD_GPU="${SCRATCH_ROOT}/walberla_build_gpu"
BUILD_CPU="${SCRATCH_ROOT}/walberla_build_cpu"

load_csf3_modules() {
    local KIND="$1"
    module purge 2>/dev/null || true
    module load compilers/gcc/14.2.0
    if [[ "${KIND}" == "gpu" ]]; then
        module load libs/cuda/12.8.1
        module load mpi/gcc/openmpi/5.0.7-cuda-12.8.1-gcc-14.2.0
    else
        module load mpi/gcc/openmpi/5.0.7-gcc-14.2.0
    fi
}

ensure_codegen_env() {
    module load apps/binapps/anaconda3/2024.10
    if [[ ! -d "${VENV_DIR}" ]]; then
        echo "Creating Python codegen venv in ${VENV_DIR} ..."
        python3 -m venv "${VENV_DIR}"
        "${VENV_DIR}/bin/pip" install --upgrade pip
    fi
    if ! "${VENV_DIR}/bin/python" -c "import lbmpy, pystencils, jinja2" >/dev/null 2>&1 || [[ ! -x "${VENV_DIR}/bin/cmake" ]] || [[ ! -x "${VENV_DIR}/bin/ninja" ]]; then
        echo "Installing codegen + CMake/Ninja tools in ${VENV_DIR} ..."
        "${VENV_DIR}/bin/pip" install "cmake>=3.28" ninja "pystencils<2.0" "lbmpy>=1.4,<2.0" jinja2 sympy numpy
    fi
    export PATH="${VENV_DIR}/bin:${PATH}"
    cmake --version | head -n 1
    # Verify lbmpy is importable
    "${VENV_DIR}/bin/python" -c "import lbmpy, pystencils, jinja2; print('lbmpy', lbmpy.__version__, 'pystencils', pystencils.__version__)"
}

build_target() {
    local KIND="$1"
    local CUDA_ARCH="${2:-80;90}"

    load_csf3_modules "${KIND}"
    ensure_codegen_env

    local BDIR="${BUILD_CPU}"
    local CUDA_FLAGS=("-DWALBERLA_BUILD_WITH_CUDA=OFF")
    if [[ "${KIND}" == "gpu" ]]; then
        BDIR="${BUILD_GPU}"
        CUDA_FLAGS=(
            "-DWALBERLA_BUILD_WITH_CUDA=ON"
            "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}"
        )
    fi

    mkdir -p "${BDIR}"
    if [[ -f "${BDIR}/CMakeCache.txt" ]] && ! grep -q "CMAKE_GENERATOR:INTERNAL=Ninja" "${BDIR}/CMakeCache.txt" 2>/dev/null; then
        echo "Cleaning stale non-Ninja CMake cache in ${BDIR} ..."
        rm -rf "${BDIR}/CMakeCache.txt" "${BDIR}/CMakeFiles"
    fi
    cmake -G Ninja -S "${WALBERLA_ROOT}" -B "${BDIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${VENV_DIR}/bin/python" \
        -DWALBERLA_DOUBLE_ACCURACY=ON \
        -DWALBERLA_BUILD_WITH_MPI=ON \
        -DWALBERLA_BUILD_WITH_OPENMP=ON \
        -DWALBERLA_BUILD_WITH_OPENMESH=ON \
        -DWALBERLA_BUILD_WITH_CODEGEN=ON \
        -DWALBERLA_BUILD_LEGACY_LBM=ON \
        -DWALBERLA_BUILD_TESTS=OFF \
        -DWALBERLA_BUILD_BENCHMARKS=OFF \
        -DWALBERLA_BUILD_TUTORIALS=OFF \
        -DWALBERLA_BUILD_EXAMPLES=OFF \
        -DWALBERLA_BUILD_DOC=OFF \
        -DWALBERLA_BUILD_SHOWCASES=ON \
        "${CUDA_FLAGS[@]}"

    cmake --build "${BDIR}" --target BarbMicroAMR -j "${SLURM_CPUS_ON_NODE:-8}"
    echo "Built BarbMicroAMR binary: ${BDIR}/apps/showcases/BarbMicroAMR/BarbMicroAMR"
}

if [[ "${MODE}" == "help" ]]; then
    sed -n '2,18p' "$0"
    exit 0
fi

if [[ "${MODE}" == "build_gpu" ]]; then
    build_target "gpu" "${ARG2:-80;90}"
    exit 0
fi

if [[ "${MODE}" == "build_cpu" ]]; then
    build_target "cpu"
    exit 0
fi

CASE_NAME="${ARG2:-barb_0_5um}"
PRM_NAME="${ARG3:-barb_micro_0_5um.prm}"
RUN_DIR="${SCRATCH_ROOT}/WALBERLA_BARB_AMR/${CASE_NAME}"

case "${MODE}" in
    dryrun)
        load_csf3_modules "cpu"
        BUILD_DIR="${BUILD_CPU}"
        [[ -x "${BUILD_GPU}/apps/showcases/BarbMicroAMR/BarbMicroAMR" ]] && BUILD_DIR="${BUILD_GPU}"
        mkdir -p "${RUN_DIR}/stl"
        cp -f "${BUILD_DIR}/apps/showcases/BarbMicroAMR/BarbMicroAMR" "${RUN_DIR}/BarbMicroAMR"
        cp -f "${SCRIPT_DIR}/barb_micro_dryrun.prm" "${RUN_DIR}/barb_micro_dryrun.prm"
        cp -f "${SCRIPT_DIR}/stl/"*.stl "${RUN_DIR}/stl/"
        cd "${RUN_DIR}"
        ./BarbMicroAMR barb_micro_dryrun.prm
        exit 0
        ;;
    gpuHNVL)
        PARTITION="gpuHNVL"; EXTRA_FLAGS=(-G 1); NTASKS=1; CPUS_PER_TASK=8; DEFAULT_TIME="04:00:00"; BUILD_DIR="${BUILD_GPU}"
        ;;
    gpuH_short)
        PARTITION="gpuH_short"; EXTRA_FLAGS=(-A gpu-ar-nwtf -G 1); NTASKS=1; CPUS_PER_TASK=8; DEFAULT_TIME="04:00:00"; BUILD_DIR="${BUILD_GPU}"
        ;;
    gpuH)
        PARTITION="gpuH"; EXTRA_FLAGS=(-A gpu-ar-nwtf -G 1); NTASKS=1; CPUS_PER_TASK=8; DEFAULT_TIME="04:00:00"; BUILD_DIR="${BUILD_GPU}"
        ;;
    gpuA)
        PARTITION="gpuA"; EXTRA_FLAGS=(-G 1); NTASKS=1; CPUS_PER_TASK=8; DEFAULT_TIME="04:00:00"; BUILD_DIR="${BUILD_GPU}"
        ;;
    gpuA_test)
        PARTITION="gpuA_test"; EXTRA_FLAGS=(-G 1); NTASKS=1; CPUS_PER_TASK=8; DEFAULT_TIME="00:30:00"; BUILD_DIR="${BUILD_GPU}"
        ;;
    gpuA2)
        PARTITION="gpuA"; EXTRA_FLAGS=(-G 2); NTASKS=2; CPUS_PER_TASK=8; DEFAULT_TIME="04:00:00"; BUILD_DIR="${BUILD_GPU}"
        ;;
    gpuL)
        PARTITION="gpuL"; EXTRA_FLAGS=(-G 1); NTASKS=1; CPUS_PER_TASK=8; DEFAULT_TIME="04:00:00"; BUILD_DIR="${BUILD_GPU}"
        ;;
    gpuL_test)
        PARTITION="gpuL_test"; EXTRA_FLAGS=(-G 1); NTASKS=1; CPUS_PER_TASK=8; DEFAULT_TIME="00:30:00"; BUILD_DIR="${BUILD_GPU}"
        ;;
    cpu)
        PARTITION="multicore"; EXTRA_FLAGS=(); NTASKS="${ARG5:-16}"; CPUS_PER_TASK=1; DEFAULT_TIME="12:00:00"; BUILD_DIR="${BUILD_CPU}"
        ;;
    *)
        echo "Unknown mode '${MODE}'. Run '$0 help' for usage."
        exit 1
        ;;
esac

WALLTIME="${ARG4:-$DEFAULT_TIME}"
BIN_PATH="${BUILD_DIR}/apps/showcases/BarbMicroAMR/BarbMicroAMR"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    if [[ ! -x "${BIN_PATH}" ]]; then
        echo "Error: Binary not found at ${BIN_PATH}. Run './submit_walberla_csf3.sh build_gpu' (or build_cpu) first."
        exit 1
    fi

    PRM_PATH="${SCRIPT_DIR}/${PRM_NAME}"
    if [[ ! -f "${PRM_PATH}" ]]; then
        echo "Error: Parameter file not found: ${PRM_PATH}"
        exit 1
    fi

    mkdir -p "${RUN_DIR}/stl"
    cp -f "${BIN_PATH}" "${RUN_DIR}/BarbMicroAMR"
    cp -f "${PRM_PATH}" "${RUN_DIR}/${PRM_NAME}"
    cp -f "${SCRIPT_DIR}/stl/"*.stl "${RUN_DIR}/stl/"
    cp -f "$0" "${RUN_DIR}/submit_walberla_csf3.sh"

    if [[ -n "${DEPENDENCY:-}" ]]; then
        EXTRA_FLAGS+=(--dependency="${DEPENDENCY}")
    fi

    JOB_ID=$(sbatch --parsable \
        -J "wb_${CASE_NAME}" \
        -p "${PARTITION}" \
        "${EXTRA_FLAGS[@]}" \
        -n "${NTASKS}" \
        -c "${CPUS_PER_TASK}" \
        -t "${WALLTIME}" \
        -D "${RUN_DIR}" \
        -o "${RUN_DIR}/walberla_%j.log" \
        "${RUN_DIR}/submit_walberla_csf3.sh" "${MODE}" "${CASE_NAME}" "${PRM_NAME}" "${WALLTIME}" "${NTASKS}")

    echo "=================================================================="
    echo "Submitted waLBerla Job ID : ${JOB_ID}"
    echo "Case Name                : ${CASE_NAME}"
    echo "Parameter File           : ${PRM_NAME}"
    echo "Partition / Tasks        : ${PARTITION} (${NTASKS} MPI ranks x ${CPUS_PER_TASK} CPUs)"
    echo "Run Directory            : ${RUN_DIR}"
    echo "Log File                 : ${RUN_DIR}/walberla_${JOB_ID}.log"
    echo "=================================================================="
    exit 0
fi

# Inside Slurm job
cd "${RUN_DIR}"
if [[ "${MODE}" == gpu* ]]; then
    load_csf3_modules "gpu"
else
    load_csf3_modules "cpu"
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-${CPUS_PER_TASK}}"
if [[ "${NTASKS}" -gt 1 ]]; then
    mpirun ./BarbMicroAMR "${PRM_NAME}"
else
    ./BarbMicroAMR "${PRM_NAME}"
fi
