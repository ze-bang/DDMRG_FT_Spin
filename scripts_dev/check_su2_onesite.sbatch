#!/bin/bash
# Does single-site TDVP work through the SU(2) reduced-tensor path?
# Decides whether the cold-pass ladder links get the measured 3x.
#SBATCH --account=def-ybkim_cpu
#SBATCH --job-name=ddmrg_su2onesite
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3:00:00
#SBATCH --nice=1000
#SBATCH --output=/lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/logs/%x_%j.out
#SBATCH --error=/lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/logs/%x_%j.err
set -uo pipefail
source /lustre09/project/6003507/zhouzb79/j1j2_tri_qfi/scripts/env.sh
cd /lustre09/project/6003507/zhouzb79/DDMRG_FT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts_dev/check_su2_onesite.py
