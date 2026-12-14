/******************************************************************************
fastcov Stage 1: per-redshift-slice non-Gaussian tables

For fixed cosmology and angular binning, tabulates on a grid of redshift
slices z_n the pieces of the CosmoCov NG integrands that do not depend on
survey area or on the redshift distributions:

  T[n][a][b]  = tri_matter_cov(k_a, k_b, a_n) / f_K^6       (connected NG)
  dP[n][a]    = delP_SSC(k_a, a_n) / f_K^2                   (SSC response)
  Pd[n][a]    = Pdelta(k_a, a_n)  / f_K^2                    (SSC, galaxy part)
  with k_a = (L_a + 0.5) / f_K(chi(a_n)) on CosmoCov's ell-node grid L_a.

Shear x shear look-up tables in CosmoCov use a coarser 20-node grid and
interpolate log(Cov); the same per-slice quantities are therefore also stored
on that grid (T20, dP20, Pd20), together with band matrices on a fine ell-node
grid (B_*_ss_fine) that let the Python layer reproduce that log interpolation.

It also writes the band-projection matrices that map an ell-node table onto
the real-space theta bins exactly as the ell1 x ell2 sums in
covariances_real_binned_fullsky_nonlimber_w.c do, and P_lin on CosmoCov's
survey-variance a-grid so that sigma_b^2 can be recomputed for any area.

Usage:
  ./cov_ng_tables <ini> <table_dir> [options]
Options:
  --nz N         number of redshift slices (default 500)
  --zmin z       lowest slice redshift (default 0.001)
  --zpivot z     slices are uniform in ln(1+z/zpivot) (default 0.1; 0 = uniform in z)
  --zmax z       highest slice redshift (default 4.0; the halo model stops at z=4)
  --nell N       ell nodes of the look-up table (default 40, same as CosmoCov)
  --chunk i n    compute only slices with index % n == i (for job arrays);
                 chunk 0 also writes the setup files
  --setup-only   write only the setup files (no trispectrum)

Run every chunk 0..n-1 with the same options; the Python layer merges them.
******************************************************************************/

#include <math.h>
#include <stdlib.h>
#if !defined(__APPLE__)
#include <malloc.h>
#endif
#include <stdio.h>
#include <assert.h>
#include <string.h>
#include <time.h>

#include <gsl/gsl_errno.h>
#include <gsl/gsl_sf_erf.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_spline.h>
#include <gsl/gsl_sf_gamma.h>
#include <gsl/gsl_sf_legendre.h>
#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_eigen.h>
#include <gsl/gsl_sf_expint.h>
#include <gsl/gsl_deriv.h>
#include <gsl/gsl_interp2d.h>
#include <gsl/gsl_spline2d.h>

#include <fftw3.h>

#include "../cosmolike_core/cfftlog/cfftlog.h"
#include "../cosmolike_core/cfftlog/utils.h"

#include "../cosmolike_core/theory/structs.c"
#include "../cosmolike_core/theory/basics.c"
#include "../cosmolike_core/theory/recompute.c"
#include "../cosmolike_core/theory/cosmo3D.c"
#include "../cosmolike_core/theory/redshift_spline.c"
#include "../cosmolike_core/theory/halo.c"
#include "../cosmolike_core/theory/cosmo2D_fourier.c"
#include "../cosmolike_core/theory/cosmo2D_nonlimber_clustering_fft_interp.c"

#include "../cosmolike_core/theory/covariances_3D.c"
#include "../cosmolike_core/theory/covariances_fourier.c"
#include "../cosmolike_core/theory/covariances_real_binned_fullsky_nonlimber_w.c"
#include "../cosmolike_core/theory/run_covariances_real_fullsky.c"
#include "../cosmolike_core/theory/cosmo2D_fullsky.c"
#include "init.c"

#include "../cosmolike_core/cfftlog/utils_complex.h"

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fastcov_utils.c"

/* k grid used to tabulate P_lin for the survey-variance (sigma_b^2) integral */
#define FASTCOV_NK_SV 4000
/* CosmoCov's shear x shear table size (bin_cov_NG_shear_shear_tomo) and the
   fine grid used to emulate its log interpolation */
#define FASTCOV_NELL_SS 20
#define FASTCOV_NELL_SS_FINE (19 * 20 + 1)

int main(int argc, char **argv)
{
  if (argc < 3) {
    fprintf(stderr, "Syntax: %s config_file table_dir [--nz N] [--zmin z] [--zmax z] [--zpivot z] [--nell N] [--chunk i n] [--setup-only]\n", argv[0]);
    exit(1);
  }
  char *inifile = argv[1];
  char *tabdir = argv[2];
  int Nz = 500, Nell = 40, ichunk = 0, nchunk = 1, setup_only = 0;
  double zmin = 0.001, zmax = 4.0, zpivot = 0.1;
  for (int i = 3; i < argc; i++) {
    if (strcmp(argv[i], "--nz") == 0 && i + 1 < argc) Nz = atoi(argv[++i]);
    else if (strcmp(argv[i], "--zmin") == 0 && i + 1 < argc) zmin = atof(argv[++i]);
    else if (strcmp(argv[i], "--zpivot") == 0 && i + 1 < argc) zpivot = atof(argv[++i]);
    else if (strcmp(argv[i], "--zmax") == 0 && i + 1 < argc) zmax = atof(argv[++i]);
    else if (strcmp(argv[i], "--nell") == 0 && i + 1 < argc) Nell = atoi(argv[++i]);
    else if (strcmp(argv[i], "--chunk") == 0 && i + 2 < argc) { ichunk = atoi(argv[++i]); nchunk = atoi(argv[++i]); }
    else if (strcmp(argv[i], "--setup-only") == 0) setup_only = 1;
    else { fprintf(stderr, "Unknown option %s\n", argv[i]); exit(1); }
  }
  if (Nz < 2 || Nell < 4 || nchunk < 1 || ichunk < 0 || ichunk >= nchunk || zmin <= 0. || zmax <= zmin) {
    fprintf(stderr, "fastcov: invalid options\n");
    exit(1);
  }
  if (zmax > 1. / limits.a_min_hm - 1. + 1.e-9) {
    fprintf(stderr, "fastcov: zmax=%g exceeds the halo-model range z<=%g\n", zmax, 1. / limits.a_min_hm - 1.);
    exit(1);
  }

  set_cosmological_parameters(inifile, 1);
  set_survey_parameters(inifile, 1);
  set_cov_parameters(inifile, 1);

  like.Ntheta = covparams.ntheta;
  like.vtmin = covparams.tmin;
  like.vtmax = covparams.tmax;
  int Ntheta = like.Ntheta;
  double *thetamin = create_double_vector(0, Ntheta);
  double *dtheta = create_double_vector(0, Ntheta - 1);
  set_angular_binning(thetamin, dtheta);

  fastcov_mkdir(tabdir);

  double *z = create_double_vector(0, Nz - 1);
  fastcov_slice_grid(Nz, zmin, zmax, zpivot, z);
  double logsmax = log(FASTCOV_LMAX_TAB);
  double ds = (logsmax - FASTCOV_LOG_LMIN) / (Nell - 1.);
  double *L = create_double_vector(0, Nell - 1);
  for (int a = 0; a < Nell; a++) L[a] = exp(FASTCOV_LOG_LMIN + a * ds);

  /* ---------------- setup files (chunk 0) ---------------- */
  if (ichunk == 0) {
    char path[600];
    snprintf(path, sizeof(path), "%s/meta.txt", tabdir);
    FILE *F = fopen(path, "w");
    if (F == NULL) { fprintf(stderr, "fastcov: cannot write %s\n", path); exit(1); }
    fprintf(F, "# fastcov Stage 1 tables (CosmoCov fork)\n");
    fprintf(F, "fastcov_version = %d\n", FASTCOV_VERSION);
    fprintf(F, "ini = %s\n", inifile);
    fprintf(F, "Omega_m = %.10e\n", cosmology.Omega_m);
    fprintf(F, "Omega_v = %.10e\n", cosmology.Omega_v);
    fprintf(F, "sigma_8 = %.10e\n", cosmology.sigma_8);
    fprintf(F, "n_spec = %.10e\n", cosmology.n_spec);
    fprintf(F, "w0 = %.10e\n", cosmology.w0);
    fprintf(F, "wa = %.10e\n", cosmology.wa);
    fprintf(F, "omb = %.10e\n", cosmology.omb);
    fprintf(F, "h0 = %.10e\n", cosmology.h0);
    fprintf(F, "ntheta = %d\n", Ntheta);
    fprintf(F, "tmin = %.10e\n", like.vtmin);
    fprintf(F, "tmax = %.10e\n", like.vtmax);
    fprintf(F, "linear_binning = %d\n", covparams.lin_bins);
    fprintf(F, "nz = %d\n", Nz);
    fprintf(F, "zmin = %.10e\n", zmin);
    fprintf(F, "zmax = %.10e\n", zmax);
    fprintf(F, "zpivot = %.10e\n", zpivot);
    fprintf(F, "nell = %d\n", Nell);
    fprintf(F, "nchunk = %d\n", nchunk);
    fprintf(F, "nell_ss = %d\n", FASTCOV_NELL_SS);
    fprintf(F, "nell_ss_fine = %d\n", FASTCOV_NELL_SS_FINE);
    fprintf(F, "nk_sv = %d\n", FASTCOV_NK_SV);
    fprintf(F, "na_sv = %d\n", Ntable.N_a);
    fprintf(F, "area_ref = %.10e\n", survey.area);
    fprintf(F, "area_conversion_factor = %.17e\n", survey.area_conversion_factor);
    fclose(F);

    fastcov_write_array(tabdir, "theta_edges", thetamin, Ntheta + 1);
    fastcov_write_array(tabdir, "z", z, Nz);
    fastcov_write_array(tabdir, "ell_nodes", L, Nell);

    /* background on the slice grid */
    double *bg = create_double_vector(0, 4 * Nz - 1);
    for (int n = 0; n < Nz; n++) {
      double a = 1. / (1. + z[n]);
      bg[4 * n + 0] = a;
      bg[4 * n + 1] = chi(a);
      bg[4 * n + 2] = f_K(chi(a));
      bg[4 * n + 3] = dchi_da(a);
    }
    fastcov_write_array(tabdir, "background", bg, 4 * Nz);
    free_double_vector(bg, 0, 4 * Nz - 1);

    /* band-projection matrices */
    struct { const char *name; int type, lmax, taper; } bands[] = {
      {"B_xip_ss", 2, 50000, 1}, {"B_xim_ss", 3, 50000, 1},   /* shear x shear */
      {"B_gt", 1, 50000, 0},                                    /* ggl x ggl, ggl x shear, cl x ggl */
      {"B_xip_gs", 2, 50000, 0}, {"B_xim_gs", 3, 50000, 0},   /* ggl x shear */
      {"B_w", 0, 50000, 0},                                     /* cl x cl, cl x ggl */
      {"B_w_cs", 0, 10000, 0},                                  /* cl x shear (LMAX=10000 upstream) */
      {"B_xip_cs", 2, 10000, 0}, {"B_xim_cs", 3, 10000, 0},
    };
    double *B = create_double_vector(0, Ntheta * Nell - 1);
    for (int b = 0; b < (int) (sizeof(bands) / sizeof(bands[0])); b++) {
      fastcov_band_matrix(bands[b].type, bands[b].lmax, bands[b].taper, thetamin, Ntheta, Nell, B);
      fastcov_write_array(tabdir, bands[b].name, B, Ntheta * Nell);
      printf("fastcov: wrote %s\n", bands[b].name);
    }
    free_double_vector(B, 0, Ntheta * Nell - 1);

    /* fine grid for emulating the shear x shear log interpolation:
       FASTCOV_NELL_SS_FINE nodes, containing the 20 coarse nodes */
    double *Bf = create_double_vector(0, Ntheta * FASTCOV_NELL_SS_FINE - 1);
    fastcov_band_matrix(2, 50000, 1, thetamin, Ntheta, FASTCOV_NELL_SS_FINE, Bf);
    fastcov_write_array(tabdir, "B_xip_ss_fine", Bf, Ntheta * FASTCOV_NELL_SS_FINE);
    fastcov_band_matrix(3, 50000, 1, thetamin, Ntheta, FASTCOV_NELL_SS_FINE, Bf);
    fastcov_write_array(tabdir, "B_xim_ss_fine", Bf, Ntheta * FASTCOV_NELL_SS_FINE);
    free_double_vector(Bf, 0, Ntheta * FASTCOV_NELL_SS_FINE - 1);

    /* P_lin on CosmoCov's survey_variance a-grid (see covariances_3D.c) */
    int Na = Ntable.N_a;
    double amin_sv = limits.a_min, amax_sv = 0.999;
    double da_sv = (amax_sv - amin_sv) / (Na - 1.);
    double *asv = create_double_vector(0, 2 * Na - 1);
    double *ksv = create_double_vector(0, FASTCOV_NK_SV - 1);
    double *plin = create_double_vector(0, Na * FASTCOV_NK_SV - 1);
    for (int i = 0; i < FASTCOV_NK_SV; i++) {
      ksv[i] = exp(log(1.e-6) + (log(1.e+6) - log(1.e-6)) * i / (FASTCOV_NK_SV - 1.));
    }
    double aa = amin_sv;
    for (int j = 0; j < Na; j++, aa += da_sv) {
      asv[2 * j] = aa;
      asv[2 * j + 1] = chi(aa);
      for (int i = 0; i < FASTCOV_NK_SV; i++) plin[j * FASTCOV_NK_SV + i] = p_lin(ksv[i], aa);
    }
    fastcov_write_array(tabdir, "sv_a_chi", asv, 2 * Na);
    fastcov_write_array(tabdir, "sv_k", ksv, FASTCOV_NK_SV);
    fastcov_write_array(tabdir, "sv_plin", plin, Na * FASTCOV_NK_SV);

    /* reference sigma_b^2 from CosmoCov itself, for the ini's area and window,
       used to check the Python implementation */
    double *sv = create_double_vector(0, Nz - 1);
    for (int n = 0; n < Nz; n++) sv[n] = survey_variance(1. / (1. + z[n]), survey.area / 41253.0);
    fastcov_write_array(tabdir, "sigma_b2_ref", sv, Nz);
    free_double_vector(sv, 0, Nz - 1);
    free_double_vector(asv, 0, 2 * Na - 1);
    free_double_vector(ksv, 0, FASTCOV_NK_SV - 1);
    free_double_vector(plin, 0, Na * FASTCOV_NK_SV - 1);
  }
  if (setup_only) {
    printf("fastcov: setup files written to %s\n", tabdir);
    return 0;
  }

  /* ---------------- per-slice tables ---------------- */
  int nmine = 0;
  for (int n = ichunk; n < Nz; n += nchunk) nmine++;
  double *idx = create_double_vector(0, nmine - 1);
  double *T = create_double_vector(0, (long) nmine * Nell * Nell - 1);
  double *dP = create_double_vector(0, nmine * Nell - 1);
  double *Pd = create_double_vector(0, nmine * Nell - 1);
  const int Nss = FASTCOV_NELL_SS;
  double *L20 = create_double_vector(0, Nss - 1);
  for (int a = 0; a < Nss; a++) L20[a] = exp(FASTCOV_LOG_LMIN + a * (logsmax - FASTCOV_LOG_LMIN) / (Nss - 1.));
  double *T20 = create_double_vector(0, (long) nmine * Nss * Nss - 1);
  double *dP20 = create_double_vector(0, nmine * Nss - 1);
  double *Pd20 = create_double_vector(0, nmine * Nss - 1);
  time_t t0 = time(NULL);
  int m = 0;
  for (int n = ichunk; n < Nz; n += nchunk, m++) {
    double a = 1. / (1. + z[n]);
    double fK = f_K(chi(a));
    idx[m] = n;
    double *Tm = T + (long) m * Nell * Nell;
    for (int i = 0; i < Nell; i++) {
      double k1 = (L[i] + 0.5) / fK;
      dP[m * Nell + i] = delP_SSC(k1, a) * pow(fK, -2.);
      Pd[m * Nell + i] = Pdelta(k1, a) * pow(fK, -2.);
      for (int j = i; j < Nell; j++) {
        double k2 = (L[j] + 0.5) / fK;
        Tm[i * Nell + j] = tri_matter_cov(k1, k2, a) * pow(fK, -6.);
        Tm[j * Nell + i] = Tm[i * Nell + j];
      }
    }
    double *T20m = T20 + (long) m * Nss * Nss;
    for (int i = 0; i < Nss; i++) {
      double k1 = (L20[i] + 0.5) / fK;
      dP20[m * Nss + i] = delP_SSC(k1, a) * pow(fK, -2.);
      Pd20[m * Nss + i] = Pdelta(k1, a) * pow(fK, -2.);
      for (int j = i; j < Nss; j++) {
        double k2 = (L20[j] + 0.5) / fK;
        T20m[i * Nss + j] = tri_matter_cov(k1, k2, a) * pow(fK, -6.);
        T20m[j * Nss + i] = T20m[i * Nss + j];
      }
    }
    printf("fastcov: slice %d/%d (z=%.4f) done, %ld s elapsed\n", n, Nz, z[n], (long) (time(NULL) - t0));
    fflush(stdout);
  }
  char name[200];
  snprintf(name, sizeof(name), "slices_idx_%04d_of_%04d", ichunk, nchunk);
  fastcov_write_array(tabdir, name, idx, nmine);
  snprintf(name, sizeof(name), "slices_T_%04d_of_%04d", ichunk, nchunk);
  fastcov_write_array(tabdir, name, T, (long) nmine * Nell * Nell);
  snprintf(name, sizeof(name), "slices_dP_%04d_of_%04d", ichunk, nchunk);
  fastcov_write_array(tabdir, name, dP, nmine * Nell);
  snprintf(name, sizeof(name), "slices_Pd_%04d_of_%04d", ichunk, nchunk);
  fastcov_write_array(tabdir, name, Pd, nmine * Nell);
  snprintf(name, sizeof(name), "slices_T20_%04d_of_%04d", ichunk, nchunk);
  fastcov_write_array(tabdir, name, T20, (long) nmine * Nss * Nss);
  snprintf(name, sizeof(name), "slices_dP20_%04d_of_%04d", ichunk, nchunk);
  fastcov_write_array(tabdir, name, dP20, nmine * Nss);
  snprintf(name, sizeof(name), "slices_Pd20_%04d_of_%04d", ichunk, nchunk);
  fastcov_write_array(tabdir, name, Pd20, nmine * Nss);
  printf("fastcov: chunk %d of %d finished (%d slices, %ld s)\n", ichunk, nchunk, nmine, (long) (time(NULL) - t0));
  return 0;
}
