/******************************************************************************
fastcov Stage 2 (C part): everything a scenario needs that depends on n(z)

For one scenario ini (area, n(z) files, bias, magnification, n_gal, sigma_e)
and an existing Stage 1 table directory, this program
  1. computes the Gaussian covariance of every block in one process (setup is
     paid once) and writes the usual CosmoCov block files with the NG column
     set to zero;
  2. writes the Limber kernels W_kappa, W_gal, the galaxy bias and the
     CosmoCov survey variance sigma_b^2 on the Stage 1 redshift slices,
     together with a list of all blocks, their tomographic bins, NG switches
     and a-integration limits, into <outdir>/fastcov_inputs/.

The Python layer (fastcov/fastcov.py) then adds the NG part.

Usage:
  ./cov_fastcov_inputs <scenario_ini> <table_dir> [--no-gauss]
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

static int imin2(int a, int b) { return a < b ? a : b; }
static int imax2(int a, int b) { return a > b ? a : b; }

static void check_match(const char *meta, const char *key, double val, double rtol)
{
  double ref = fastcov_meta_double(meta, key);
  if (fabs(ref - val) > rtol * fmax(fabs(ref), 1.e-12) && fabs(ref - val) > 1.e-12) {
    fprintf(stderr, "fastcov: %s in the scenario ini (%g) differs from the Stage 1 tables (%g).\n"
            "Cosmology and angular binning must match; rerun Stage 1 for this setup.\n", key, val, ref);
    exit(1);
  }
}

/* one line of blocks.txt */
static void write_block(FILE *F, int k, const char *type, int z1, int z2, int z3, int z4,
                        int pm1, int pm2, int ng_allowed, double a1, double a2,
                        const char *outfile)
{
  fprintf(F, "%d %s %d %d %d %d %d %d %d %.12e %.12e %s%s_%d\n", k, type, z1, z2, z3, z4,
          pm1, pm2, ng_allowed, a1, a2, covparams.outdir, outfile, k);
}

int main(int argc, char **argv)
{
  if (argc < 3) {
    fprintf(stderr, "Syntax: %s scenario_ini table_dir [--no-gauss]\n", argv[0]);
    exit(1);
  }
  char *inifile = argv[1];
  char *tabdir = argv[2];
  int do_gauss = 1;
  for (int i = 3; i < argc; i++) {
    if (strcmp(argv[i], "--no-gauss") == 0) do_gauss = 0;
    else { fprintf(stderr, "Unknown option %s\n", argv[i]); exit(1); }
  }

  set_cosmological_parameters(inifile, 1);
  set_survey_parameters(inifile, 1);
  set_cov_parameters(inifile, 1);
  init_source_sample(redshift.shear_REDSHIFT_FILE, tomo.shear_Nbin);
  init_lens_sample(redshift.clustering_REDSHIFT_FILE, tomo.clustering_Nbin);

  like.Ntheta = covparams.ntheta;
  like.vtmin = covparams.tmin;
  like.vtmax = covparams.tmax;
  int Ntheta = like.Ntheta;
  double *thetamin = create_double_vector(0, Ntheta);
  double *dtheta = create_double_vector(0, Ntheta - 1);
  set_angular_binning(thetamin, dtheta);

  /* ---- consistency with Stage 1 ---- */
  char meta[600];
  snprintf(meta, sizeof(meta), "%s/meta.txt", tabdir);
  check_match(meta, "Omega_m", cosmology.Omega_m, 1.e-8);
  check_match(meta, "Omega_v", cosmology.Omega_v, 1.e-8);
  check_match(meta, "sigma_8", cosmology.sigma_8, 1.e-8);
  check_match(meta, "n_spec", cosmology.n_spec, 1.e-8);
  check_match(meta, "w0", cosmology.w0, 1.e-8);
  check_match(meta, "wa", cosmology.wa, 1.e-8);
  check_match(meta, "omb", cosmology.omb, 1.e-8);
  check_match(meta, "h0", cosmology.h0, 1.e-8);
  check_match(meta, "ntheta", (double) Ntheta, 1.e-12);
  check_match(meta, "tmin", like.vtmin, 1.e-8);
  check_match(meta, "tmax", like.vtmax, 1.e-8);
  check_match(meta, "linear_binning", (double) covparams.lin_bins, 1.e-12);

  int Nz = (int) fastcov_meta_double(meta, "nz");
  double zmin = fastcov_meta_double(meta, "zmin");
  double zmax = fastcov_meta_double(meta, "zmax");
  double zpivot = fastcov_meta_double(meta, "zpivot");
  double *z = create_double_vector(0, Nz - 1);
  fastcov_slice_grid(Nz, zmin, zmax, zpivot, z);

  char indir[600];
  snprintf(indir, sizeof(indir), "%s", covparams.outdir);
  fastcov_mkdir(indir);
  snprintf(indir, sizeof(indir), "%sfastcov_inputs", covparams.outdir);
  fastcov_mkdir(indir);

  /* ---- kernels on the slice grid ---- */
  int Ns = tomo.shear_Nbin, Nl = tomo.clustering_Nbin;
  double *Wk = create_double_vector(0, Ns * Nz - 1);
  double *Wg = create_double_vector(0, Nl * Nz - 1);
  double *bg = create_double_vector(0, Nl * Nz - 1);
  double *sv = create_double_vector(0, Nz - 1);
  double fsky = survey.area / 41253.0;
  for (int n = 0; n < Nz; n++) {
    double a = 1. / (1. + z[n]);
    double fK = f_K(chi(a));
    for (int s = 0; s < Ns; s++) Wk[s * Nz + n] = W_kappa(a, fK, (double) s);
    for (int l = 0; l < Nl; l++) {
      Wg[l * Nz + n] = W_gal(a, (double) l);
      bg[l * Nz + n] = gbias.b1_function(1. / a - 1., l);
    }
    sv[n] = survey_variance(a, fsky);
  }
  fastcov_write_array(indir, "W_kappa", Wk, Ns * Nz);
  fastcov_write_array(indir, "W_gal", Wg, Nl * Nz);
  fastcov_write_array(indir, "bias", bg, Nl * Nz);
  fastcov_write_array(indir, "sigma_b2", sv, Nz);

  double zmax_samples = 0.;
  for (int s = 0; s < Ns; s++) zmax_samples = fmax(zmax_samples, tomo.shear_zmax[s]);
  for (int l = 0; l < Nl; l++) zmax_samples = fmax(zmax_samples, tomo.clustering_zmax[l]);

  char path[700];
  snprintf(path, sizeof(path), "%s/meta.txt", indir);
  FILE *F = fopen(path, "w");
  fprintf(F, "# fastcov Stage 2 inputs for one scenario\n");
  fprintf(F, "fastcov_version = %d\n", FASTCOV_VERSION);
  fprintf(F, "ini = %s\n", inifile);
  fprintf(F, "table_dir = %s\n", tabdir);
  fprintf(F, "area = %.10e\n", survey.area);
  fprintf(F, "area_conversion_factor = %.17e\n", survey.area_conversion_factor);
  fprintf(F, "footprint_file = %s\n", strlen(covparams.C_FOOTPRINT_FILE) ? covparams.C_FOOTPRINT_FILE : "none");
  {
    FILE *Ffp = fopen(covparams.C_FOOTPRINT_FILE, "r");
    fprintf(F, "uses_footprint = %d\n", Ffp != NULL);
    if (Ffp) fclose(Ffp);
  }
  fprintf(F, "ng = %d\n", covparams.ng);
  fprintf(F, "cng = %d\n", covparams.cng);
  fprintf(F, "full_tomo = %d\n", covparams.full_tomo);
  fprintf(F, "source_nbin = %d\n", Ns);
  fprintf(F, "lens_nbin = %d\n", Nl);
  fprintf(F, "ntheta = %d\n", Ntheta);
  fprintf(F, "zmax_samples = %.6e\n", zmax_samples);
  fprintf(F, "outdir = %s\n", covparams.outdir);
  fprintf(F, "filename = %s\n", covparams.filename);
  fclose(F);
  if (zmax_samples > zmax + 1.e-6) {
    fprintf(stderr, "fastcov: WARNING the n(z) extend to z=%g but the Stage 1 slices stop at z=%g;\n"
            "         the NG integrals will be truncated. Rerun Stage 1 with a larger --zmax.\n", zmax_samples, zmax);
  }

  /* ---- Gaussian blocks + block list (same ordering as compute_covariances_real.c) ---- */
  int ng_flag = covparams.ng;
  covparams.ng = 0;  /* Gaussian only in C; NG is added by the Python layer */
  snprintf(path, sizeof(path), "%s/blocks.txt", indir);
  FILE *FB = fopen(path, "w");
  fprintf(FB, "# k type z1 z2 z3 z4 pm1 pm2 ng_allowed a_min a_max block_file\n");
  char OUTFILE[400];
  int k = 1, l, m;
  time_t t0 = time(NULL);
  if (strcmp(covparams.ss, "true") == 0) {
    int pms[3][2] = {{1, 1}, {0, 0}, {1, 0}};
    const char *tag[3] = {"++", "--", "+-"};
    for (int p = 0; p < 3; p++) {
      sprintf(OUTFILE, "%s_ssss_%s_cov_Ntheta%d_Ntomo%d", covparams.filename, tag[p], Ntheta, tomo.shear_Nbin);
      for (l = 0; l < tomo.shear_Npowerspectra; l++) {
        for (m = (p == 2 ? 0 : l); m < tomo.shear_Npowerspectra; m++) {
          int z1 = Z1(l), z2 = Z2(l), z3 = Z1(m), z4 = Z2(m);
          int zm = imin2(imin2(z1, z2), imin2(z3, z4));
          write_block(FB, k, "ssss", z1, z2, z3, z4, pms[p][0], pms[p][1], 1, amin_source(zm), amax_source(zm), OUTFILE);
          if (do_gauss) run_cov_shear_shear_real_bin(OUTFILE, covparams.outdir, thetamin, dtheta, Ntheta, l, m, pms[p][0], pms[p][1], k);
          k++;
        }
      }
    }
  }
  if (strcmp(covparams.ll, "true") == 0) {
    sprintf(OUTFILE, "%s_llll_cov_Ntheta%d_Ntomo%d", covparams.filename, Ntheta, tomo.shear_Nbin);
    for (l = 0; l < tomo.clustering_Npowerspectra; l++) {
      for (m = l; m < tomo.clustering_Npowerspectra; m++) {
        int z1, z2, z3, z4;
        if (covparams.full_tomo) { z1 = Zcl1(l); z2 = Zcl2(l); z3 = Zcl1(m); z4 = Zcl2(m); }
        else { z1 = l; z2 = l; z3 = m; z4 = m; }
        int zmx = imax2(imax2(z1, z2), imax2(z3, z4)), zmn = imin2(imin2(z1, z2), imin2(z3, z4));
        write_block(FB, k, "llll", z1, z2, z3, z4, 0, 0, z1 == z3, amin_lens(zmx), amax_lens(zmn), OUTFILE);
        if (do_gauss) run_cov_clustering_real_bin(OUTFILE, covparams.outdir, thetamin, dtheta, Ntheta, l, m, k);
        k++;
      }
    }
  }
  if (strcmp(covparams.ls, "true") == 0) {
    sprintf(OUTFILE, "%s_lsls_cov_Ntheta%d_Ntomo%d", covparams.filename, Ntheta, tomo.shear_Nbin);
    for (l = 0; l < tomo.ggl_Npowerspectra; l++) {
      for (m = l; m < tomo.ggl_Npowerspectra; m++) {
        int zl1 = ZL(l), zs1 = ZS(l), zl2 = ZL(m), zs2 = ZS(m);
        int ok = (zl1 == zl2) && test_zoverlap(zl1, zs1) * test_zoverlap(zl2, zs2);
        write_block(FB, k, "lsls", zl1, zs1, zl2, zs2, 0, 0, ok, amin_lens(imax2(zl1, zl2)), amax_lens(imin2(zl1, zl2)), OUTFILE);
        if (do_gauss) run_cov_ggl_real_bin(OUTFILE, covparams.outdir, thetamin, dtheta, Ntheta, l, m, k);
        k++;
      }
    }
  }
  if (strcmp(covparams.ls, "true") == 0 && strcmp(covparams.ss, "true") == 0) {
    for (int pm = 1; pm >= 0; pm--) {
      sprintf(OUTFILE, "%s_lsss_%s_cov_Ntheta%d_Ntomo%d", covparams.filename, pm ? "+" : "-", Ntheta, tomo.shear_Nbin);
      for (l = 0; l < tomo.ggl_Npowerspectra; l++) {
        for (m = 0; m < tomo.shear_Npowerspectra; m++) {
          int zl = ZL(l), zs = ZS(l), z3 = Z1(m), z4 = Z2(m);
          int ok = test_zoverlap(zl, zs) * test_zoverlap(zl, z3) * test_zoverlap(zl, z4);
          write_block(FB, k, "lsss", zl, zs, z3, z4, 0, pm, ok, amin_lens(zl), amax_lens(zl), OUTFILE);
          if (do_gauss) run_cov_ggl_shear_real_bin(OUTFILE, covparams.outdir, thetamin, dtheta, Ntheta, l, m, pm, k);
          k++;
        }
      }
    }
  }
  if (strcmp(covparams.ll, "true") == 0 && strcmp(covparams.ss, "true") == 0) {
    for (int pm = 1; pm >= 0; pm--) {
      sprintf(OUTFILE, "%s_llss_%s_cov_Ntheta%d_Ntomo%d", covparams.filename, pm ? "+" : "-", Ntheta, tomo.shear_Nbin);
      for (l = 0; l < tomo.clustering_Npowerspectra; l++) {
        for (m = 0; m < tomo.shear_Npowerspectra; m++) {
          int z1, z2;
          if (covparams.full_tomo) { z1 = Zcl1(l); z2 = Zcl2(l); }
          else { z1 = l; z2 = l; }
          int z3 = Z1(m), z4 = Z2(m);
          int ok = test_zoverlap(z1, z3) * test_zoverlap(z1, z4);
          write_block(FB, k, "llss", z1, z2, z3, z4, 0, pm, ok, amin_lens(imax2(z1, z2)), amax_lens(imin2(z1, z2)), OUTFILE);
          if (do_gauss) run_cov_clustering_shear_real_bin(OUTFILE, covparams.outdir, thetamin, dtheta, Ntheta, l, m, pm, k);
          k++;
        }
      }
    }
  }
  if (strcmp(covparams.ll, "true") == 0 && strcmp(covparams.ls, "true") == 0) {
    sprintf(OUTFILE, "%s_llls_cov_Ntheta%d_Ntomo%d", covparams.filename, Ntheta, tomo.shear_Nbin);
    for (l = 0; l < tomo.clustering_Npowerspectra; l++) {
      for (m = 0; m < tomo.ggl_Npowerspectra; m++) {
        int z1, z2;
        if (covparams.full_tomo) { z1 = Zcl1(l); z2 = Zcl2(l); }
        else { z1 = l; z2 = l; }
        int zl = ZL(m), zs = ZS(m);
        int ok = (z1 == zl) && test_zoverlap(z1, zs) * test_zoverlap(zl, zs);
        write_block(FB, k, "llls", z1, z2, zl, zs, 0, 0, ok, amin_lens(z1), amax_lens(z2), OUTFILE);
        if (do_gauss) run_cov_clustering_ggl_real_bin(OUTFILE, covparams.outdir, thetamin, dtheta, Ntheta, l, m, k);
        k++;
      }
    }
  }
  fclose(FB);
  covparams.ng = ng_flag;
  printf("fastcov: %d blocks; Gaussian %s in %ld s; inputs in %s\n", k - 1,
         do_gauss ? "computed" : "skipped", (long) (time(NULL) - t0), indir);
  return 0;
}
