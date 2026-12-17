#!/usr/bin/env bash
# ==============================================================================
# Local Laptop Build & Run Script for waLBerla BarbMicroAMR inside WSL2 Ubuntu
#
# Usage:
#   ./run_local_wsl.sh [PRM_FILE] [MPI_RANKS] [BUILD_ONLY]
#
# Defaults:
#   PRM_FILE   = barb_micro_local_test.prm
#   MPI_RANKS  = 8
#   BUILD_ONLY = 0  (set to 1 to build BarbMicroAMR without running)
# ==============================================================================

set -euo pipefail

PRM_FILE="${1:-barb_micro_local_test.prm}"
MPI_RANKS="${2:-8}"
BUILD_ONLY="${3:-0}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
WALBERLA_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd -P)"

VENV_DIR="${HOME}/walberla_venv"
BUILD_DIR="${HOME}/walberla_build_local"

if [[ ! -x "${VENV_DIR}/bin/python" ]] || ! "${VENV_DIR}/bin/python" -c "import lbmpy, pystencils, jinja2" >/dev/null 2>&1 || [[ ! -x "${VENV_DIR}/bin/cmake" ]] || [[ ! -x "${VENV_DIR}/bin/ninja" ]]; then
    echo "Setting up Python/CMake/Ninja toolchain in ${VENV_DIR} ..."
    python3 -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --upgrade pip
    "${VENV_DIR}/bin/pip" install cmake ninja "pystencils<2.0" "lbmpy>=1.4,<2.0" jinja2 sympy numpy
fi

export PATH="${VENV_DIR}/bin:${PATH}"

echo "Toolchain versions:"
cmake --version | head -n 1
ninja --version | head -n 1
"${VENV_DIR}/bin/python" -c "import lbmpy, pystencils; print('lbmpy', lbmpy.__version__, '| pystencils', pystencils.__version__)"

mkdir -p "${BUILD_DIR}"

if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
    cmake -G Ninja -S "${WALBERLA_ROOT}" -B "${BUILD_DIR}" \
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
        -DWALBERLA_BUILD_WITH_CUDA=OFF
fi

cmake --build "${BUILD_DIR}" --target BarbMicroAMR -j "$(nproc)"

BIN_PATH="${BUILD_DIR}/apps/showcases/BarbMicroAMR/BarbMicroAMR"
echo "Built binary: ${BIN_PATH}"

if [[ "${BUILD_ONLY}" == "1" ]]; then
    exit 0
fi

PRM_PATH="${SCRIPT_DIR}/${PRM_FILE}"
if [[ ! -f "${PRM_PATH}" ]]; then
    echo "Error: Parameter file not found: ${PRM_PATH}"
    exit 1
fi

CASE_STEM="$(basename "${PRM_FILE}" .prm)"
RUN_DIR="${HOME}/walberla_local_runs/${CASE_STEM}"
mkdir -p "${RUN_DIR}/stl"
cp -f "${BIN_PATH}" "${RUN_DIR}/BarbMicroAMR"
cp -f "${PRM_PATH}" "${RUN_DIR}/${PRM_FILE}"
cp -f "${SCRIPT_DIR}/stl/"*.stl "${RUN_DIR}/stl/"

cd "${RUN_DIR}"
export OMP_NUM_THREADS=1
echo "Running BarbMicroAMR on ${MPI_RANKS} MPI ranks (OMP_NUM_THREADS=${OMP_NUM_THREADS}) in ${RUN_DIR} ..."
mpirun --oversubscribe -np "${MPI_RANKS}" ./BarbMicroAMR "${PRM_FILE}"

# Copy CSV / convergence logs to repo local_results and VTK outputs to a short Windows path (avoids MAX_PATH & OneDrive sync)
LOCAL_RES_DIR="${SCRIPT_DIR}/local_results/${CASE_STEM}"
WIN_VTK_DIR="/mnt/c/Users/m58387as/walberla_local_vtk/${CASE_STEM}"
mkdir -p "${LOCAL_RES_DIR}" "${WIN_VTK_DIR}"
for out_sub in "${RUN_DIR}"/export*; do
    if [[ -d "${out_sub}" ]]; then
        cp -f "${out_sub}/convergence.dat" "${LOCAL_RES_DIR}/" 2>/dev/null || true
        cp -f "${out_sub}/barbs_results.csv" "${LOCAL_RES_DIR}/" 2>/dev/null || true
        cp -f "${out_sub}/SetupBlockForest.vtk" "${WIN_VTK_DIR}/" 2>/dev/null || true
        if [[ -d "${out_sub}/vtk_out" ]]; then
            rm -rf "${WIN_VTK_DIR}/vtk_out"
            cp -r "${out_sub}/vtk_out" "${WIN_VTK_DIR}/"
        fi
        echo "Run output directory (WSL): ${out_sub}"
    fi
done
echo "Summary results copied to: ${LOCAL_RES_DIR}"
echo "VTK mesh outputs copied to: ${WIN_VTK_DIR}"
