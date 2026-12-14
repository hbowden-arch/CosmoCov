#!/bin/bash
# fastcov Stage 1 as a Slurm job array: one array task per chunk of redshift slices.
# Edit the #SBATCH lines and the variables below for your cluster, then:
#   cd /path/to/CosmoCov/covs && sbatch ../fastcov/scripts/stage1_slurm.sh
#
# With the defaults (500 slices, 40 + 20 ell nodes) the whole Stage 1 costs
# roughly 6-10 CPU-minutes, so a handful of chunks is plenty. Every chunk must use
# the same --nz/--zmin/--zmax/--zpivot/--nell values.
#SBATCH --job-name=fastcov_stage1
#SBATCH --array=0-7
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=fastcov_stage1_%A_%a.log

set -euo pipefail
# module load gsl fftw      # uncomment / adapt if your cluster uses modules

INI=${INI:-ini_files/cov_test.ini}      # any ini with the target cosmology and theta binning
TABLES=${TABLES:-fastcov_tables/test}   # output directory for the tables
NCHUNK=${SLURM_ARRAY_TASK_COUNT:-8}

./cov_ng_tables "$INI" "$TABLES" --chunk "${SLURM_ARRAY_TASK_ID}" "$NCHUNK"
