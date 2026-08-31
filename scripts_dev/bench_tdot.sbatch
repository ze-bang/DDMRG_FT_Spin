#!/bin/bash
# A/B the tensordot plan cache on the production matvec, both arms in one
# process (prep paid once).  Also prints peak RSS and plan-cache occupancy --
# the first version of the cache OOM-killed a 24 GB job.
#SBATCH --account=def-ybkim_cpu
#SBATCH --job-name=ddmrg_benchtdot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=/lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/logs/%x_%j.out
#SBATCH --error=/lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/logs/%x_%j.err
set -uo pipefail
source /lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/scripts/env.sh
cd /lustre09/project/6003507/zhouzb79/DDMRG_FT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BENCH_CHI=${BENCH_CHI:-256} python -u scripts_dev/bench_tdot.py
