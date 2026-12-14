# fastcov: CosmoCov covariances for many survey areas and n(z)

`fastcov` splits a CosmoCov curved-sky 3x2pt covariance into a part that only
depends on cosmology and angular binning (computed once) and a part that
depends on the survey scenario (computed in seconds). It is an additive layer:
the stock `./cov` program and its code paths are unchanged, so you can always
validate against it.

| What changes                        | What you run                                   | Typical cost |
|-------------------------------------|------------------------------------------------|--------------|
| Cosmology or theta binning          | Stage 1: `cov_ng_tables`                       | ~6-10 CPU-min |
| n(z), bias, b_mag, n_gal, sigma_e, area | `cov_fastcov_inputs` + `fastcov.py ng`     | seconds      |
| Area only (same n(z))               | `fastcov.py areas` (no C run)                  | < 1 s per area |

For comparison, stock CosmoCov needs roughly 5-15 minutes per NG block on one
core for the 2+2-bin test ini (66 blocks), and much longer for a 10+10-bin
Roman setup.

## How it works

Every NG integrand in `cosmolike_core/theory/covariances_fourier.c` is

    Cov_NG(l1,l2) = ∫ dχ W_i W_j W_k W_l(χ) [ T(k1,k2;z) / (Ω χ^6)
                    + σ_b²(z)/χ^4 R_ij(k1,z) R_kl(k2,z) ],   R = delP_SSC − c·b·Pdelta

* **Stage 1** (`covs/cov_ng_tables`) tabulates T, delP_SSC and Pdelta on redshift
  slices at CosmoCov's own ℓ-node grid (40 nodes; plus the 20-node grid used for
  shear x shear), and writes band matrices that turn an ℓ-node table into the
  θ-bin covariance exactly as the ℓ1×ℓ2 double sums in
  `covariances_real_binned_fullsky_nonlimber_w.c` do (same Legendre kernels,
  same bilinear interpolation, same high-ℓ taper, same LMAX per block type).
* **Stage 2, C part** (`covs/cov_fastcov_inputs`) reads a normal CosmoCov ini for
  the scenario, computes all Gaussian blocks in one process (writing the usual
  block files with the NG column set to 0), and writes the Limber kernels, bias,
  σ_b²(z) and the list of blocks to `<outdir>/fastcov_inputs/`.
* **Stage 2, Python part** (`fastcov/fastcov.py`) forms the weighted sums over
  slices and projects them to θ bins, then rewrites the block files with the NG
  column filled, and saves the full matrices (Gaussian, connected NG, SSC
  separately) to an `.npz`.

Area enters only as 1/Ω in Gaussian and connected NG, and through σ_b²(z) in
SSC. For area-only sweeps `fastcov.py areas` rescales the first two and
recomputes σ_b² for a disk of the new area from the tabulated P_lin (this is
CosmoCov's default window when no `c_footprint_file` is given).

## Building on a remote cluster

You need a C compiler, GSL and FFTW3 (the same as stock CosmoCov), plus Python 3
with numpy and scipy for the Python layer.

```bash
git clone https://github.com/hbowden-arch/CosmoCov.git
cd CosmoCov
git checkout claude/project-thread-qxzvpy        # until this branch is merged
cd covs

# make GSL/FFTW visible, e.g.
module load gsl fftw          # names differ between clusters: `module avail gsl`

make cov_curved               # stock ./cov (for validation runs)
make fastcov                  # ./cov_ng_tables and ./cov_fastcov_inputs
```

The Makefile's `opt_home` flags look in `/usr/local`. If your modules install
elsewhere, either use the NERSC-style targets, which read the paths from
environment variables,

```bash
export GSL_DIR=/path/to/gsl FFTW_INC=/path/to/fftw/include FFTW_DIR=/path/to/fftw/lib
make nersc_cov_curved nersc_fastcov
```

or add the paths for one build: `make fastcov opt_home="-std=gnu99 -O3 -ffast-math -I$GSL_DIR/include -L$GSL_DIR/lib -I$FFTW_INC -L$FFTW_DIR -lgsl -lgslcblas -lfftw3 -lm"`.
If the run fails with `error while loading shared libraries`, the module must
also be loaded at run time (or add `-Wl,-rpath,$GSL_DIR/lib`).

Python: use whatever environment your cluster provides with numpy and scipy
(for example `module load python` or a conda env). Nothing has to be compiled.

All commands below are run from `covs/`, because CosmoCov ini files use paths
relative to it.

## Running

### 1. Stage 1 tables (once per cosmology + θ binning)

```bash
./cov_ng_tables ini_files/my_reference.ini fastcov_tables/my_cosmo
```

Only the cosmology, `tmin`, `tmax`, `ntheta` and `linear_binning` of that ini
matter here; n(z) and area do not. To spread the work over a job array, run
chunks `i = 0..n-1` with the same options (`scripts/stage1_slurm.sh` is a Slurm
template):

```bash
./cov_ng_tables ini_files/my_reference.ini fastcov_tables/my_cosmo --chunk $i $n
```

Options: `--nz` slices (default 500), `--zmin` (0.001), `--zmax` (4.0, the
halo-model limit in CosmoCov), `--zpivot` (0.1; slices are uniform in
ln(1+z/zpivot), i.e. logarithmic at low z), `--nell` (40, CosmoCov's table size).
The slices must cover your n(z): `cov_fastcov_inputs` warns if they don't.

### 2. One scenario

Write a normal CosmoCov ini for the scenario (`area`, `shear_REDSHIFT_FILE`,
`clustering_REDSHIFT_FILE`, bins, `source_n_gal`, `lens_n_gal`,
`lens_tomogbias`, `lens_tomo_bmag`, `sigma_e`, `ng`, `cng`, `outdir`,
`filename`), with the same cosmology and θ binning as Stage 1, then

```bash
../fastcov/scripts/run_scenario.sh ini_files/my_scenario.ini fastcov_tables/my_cosmo
```

which is the same as

```bash
./cov_fastcov_inputs ini_files/my_scenario.ini fastcov_tables/my_cosmo
python3 ../fastcov/fastcov.py ng --tables fastcov_tables/my_cosmo \
        --inputs <outdir>/fastcov_inputs --npz <outdir>/<filename>_fastcov.npz
```

`<outdir>` then holds the usual CosmoCov block files (column 8 Gaussian,
column 9 NG) and `order_*` files, so `cat <outdir>/t* > cov; python plot.py cov`
works as before. The `.npz` has the full matrices `gauss`, `cng`, `ssc`,
`total` in the data-vector order of the `order_*` files.

### 3. Area sweep with fixed n(z)

```bash
python3 ../fastcov/fastcov.py areas --tables fastcov_tables/my_cosmo \
        --inputs <outdir>/fastcov_inputs --areas 1000 2000 5000 10000 --out sweeps/roman
```

writes `sweeps/roman_A1000.npz`, … (add `--blocks` for CosmoCov-format files).
From Python:

```python
import sys; sys.path.insert(0, "../fastcov")
import fastcov
fc = fastcov.FastCov("fastcov_tables/my_cosmo", "<outdir>/fastcov_inputs")
res = fc.compute(area=2000.0)          # dict: gauss, cng, ssc, total
```

### Validating against stock CosmoCov

```bash
./cov 1 ini_files/my_scenario_ref.ini          # same ini, different outdir
python3 ../fastcov/validate.py --ref <ref_outdir> --fast <outdir>
```

`validate.py` compares every block present in both directories and, when the
reference is complete, also prints the eigenvalue range of C_ref⁻¹ C_fast.

## Accuracy (test ini, 2+2 bins, 12300 deg²)

See the pull request description for the current validation table. In short:
the Gaussian part is bit-identical to `./cov`, and the NG part agrees with
stock CosmoCov at the 10⁻³ level for blocks with lenses, and at the
CosmoCov-integrator level for shear x shear. The connected NG and SSC
integrals in CosmoCov use GSL cquad at 1% relative tolerance, so agreement much
better than ~0.5% is not meaningful for any block.

## Limitations and future options

* **Footprints.** Version 1 targets idealized areas (disk window for σ_b², no
  `w_mask` correction). A `c_footprint_file` in the scenario ini is still
  honoured by `cov_fastcov_inputs` (σ_b² and the noise term then come from
  CosmoCov's mask routines), but `fastcov.py areas` refuses to rescale such a
  scenario. For Roman masks later: compute σ_b²(z) from the mask C_ℓ on the
  Stage 1 slices and pass it as `FastCov.compute(sigma_b2=...)`.
* **Cosmology is fixed** by Stage 1; the scenario ini must match it (checked).
* **Bias model** is CosmoCov's: galaxy cNG = b⁴ × matter trispectrum, SSC
  galaxy response delP_SSC − c·b·Pdelta. Per-bin b (and b(z) within a bin) is
  applied at Stage 2.
* **IA** enters the Gaussian only, as in CosmoCov.
* **n_gal** is a separate ini input, as in CosmoCov; keep it consistent with any
  change in n(z) by hand.
