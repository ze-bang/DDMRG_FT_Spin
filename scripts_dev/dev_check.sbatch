#!/bin/bash
# Perf-branch dev job: the 1TDVP environment isolation script, then the full
# test suite (which now exercises the warm-started correction vector).
#SBATCH --account=def-ybkim_cpu
#SBATCH --job-name=ddmrg_dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=/lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/logs/%x_%j.out
#SBATCH --error=/lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/logs/%x_%j.err
set -uo pipefail
source /lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/scripts/env.sh
cd /lustre09/project/6003507/zhouzb79/DDMRG_FT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "############ 1TDVP zero-site isolation ############"
python -u scripts_dev/debug_tdvp1_env.py || true
echo "############ tdvp1 tests (which xfail now XPASSes?) ############"
python -m pytest tests/test_tdvp1.py -rX -q ${PYTEST_ARGS:-} 2>&1 | tail -15
