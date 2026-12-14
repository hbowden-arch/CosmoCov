#!/bin/bash
# Full covariance (Gaussian + connected NG + SSC) for one scenario ini, using
# existing Stage 1 tables. Run from the covs/ directory:
#   ../fastcov/scripts/run_scenario.sh ini_files/my_scenario.ini fastcov_tables/test
# The ini's outdir receives CosmoCov-format block files and <filename>_fastcov.npz.
set -euo pipefail
INI=$1
TABLES=$2
PY=${PYTHON:-python3}

./cov_fastcov_inputs "$INI" "$TABLES"
OUTDIR=$(awk -F':' '$1 ~ /^[ \t]*outdir[ \t]*$/ {gsub(/[ \t]/, "", $2); print $2}' "$INI")
FILENAME=$(awk -F':' '$1 ~ /^[ \t]*filename[ \t]*$/ {gsub(/[ \t]/, "", $2); print $2}' "$INI")
"$PY" ../fastcov/fastcov.py ng --tables "$TABLES" --inputs "${OUTDIR}fastcov_inputs" \
      --npz "${OUTDIR}${FILENAME}_fastcov.npz"
