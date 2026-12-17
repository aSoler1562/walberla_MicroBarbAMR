#!/bin/bash --login
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
cd "${SCRIPT_DIR}"

./submit_walberla_csf3.sh gpuA shingled_L3_1_25um  shingled_octree_L3_1_25um.prm  04:00:00
./submit_walberla_csf3.sh gpuA shingled_L4_0_625um shingled_octree_L4_0_625um.prm 08:00:00
./submit_walberla_csf3.sh gpuA shingled_L5_0_3125um shingled_octree_L5_0_3125um.prm 12:00:00
