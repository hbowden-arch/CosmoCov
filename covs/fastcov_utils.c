/******************************************************************************
fastcov: helpers shared by the fast area / dn/dz covariance drivers
  compute_ng_tables.c   (Stage 1: per-redshift-slice NG tables, once per cosmology)
  compute_fastcov_inputs.c (Stage 2: Gaussian blocks + kernels for one scenario)

These files are additive: they include the stock CosmoCov sources and do not
change any upstream code path.
******************************************************************************/

#include <errno.h>

#define FASTCOV_VERSION 1

/* ell-node grid used by every bin_cov_NG_*_tomo look-up table in
   covariances_fourier.c: Ntab nodes, uniform in ln(ell) on [ln 1, ln 5e4]. */
#define FASTCOV_LOG_LMIN 0.0
#define FASTCOV_LMAX_TAB 5.e+4

static void fastcov_write_array(const char *dir, const char *name, double *data, long n)
{
  char path[600];
  snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
  FILE *F = fopen(path, "wb");
  if (F == NULL) {
    fprintf(stderr, "fastcov: cannot open %s for writing\n", path);
    exit(1);
  }
  if ((long) fwrite(data, sizeof(double), n, F) != n) {
    fprintf(stderr, "fastcov: short write to %s\n", path);
    exit(1);
  }
  fclose(F);
}

static void fastcov_mkdir(const char *dir)
{
  struct stat st = {0};
  if (stat(dir, &st) == -1) {
    /* several job-array tasks may create the directory at the same time */
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
      fprintf(stderr, "fastcov: cannot create directory %s\n", dir);
      exit(1);
    }
  }
}

/* Read a "key = value" entry from a fastcov meta.txt file. Returns 1 if found. */
static int fastcov_meta_get(const char *metafile, const char *key, char *value, int nvalue)
{
  FILE *F = fopen(metafile, "r");
  if (F == NULL) {
    fprintf(stderr, "fastcov: cannot open %s\n", metafile);
    exit(1);
  }
  char line[2048], k[256], v[1700];
  int found = 0;
  while (fgets(line, sizeof(line), F)) {
    if (line[0] == '#') continue;
    if (sscanf(line, " %255[^= ] = %1699[^\n]", k, v) == 2 && strcmp(k, key) == 0) {
      snprintf(value, nvalue, "%s", v);
      found = 1;
      break;
    }
  }
  fclose(F);
  return found;
}

static double fastcov_meta_double(const char *metafile, const char *key)
{
  char v[1700];
  if (!fastcov_meta_get(metafile, key, v, sizeof(v))) {
    fprintf(stderr, "fastcov: key %s missing from %s\n", key, metafile);
    exit(1);
  }
  return atof(v);
}

/* Redshift slice grid of the NG tables on [zmin, zmax].
   zpivot > 0: uniform in u = ln(1 + z/zpivot), i.e. spacing dz proportional to
   (z + zpivot): logarithmic below zpivot (needed because the low-ell NG
   integrands peak at very low z) and close to uniform above it.
   zpivot <= 0: uniform in z. */
static void fastcov_slice_grid(int Nz, double zmin, double zmax, double zpivot, double *z)
{
  for (int n = 0; n < Nz; n++) {
    double f = (Nz == 1) ? 0. : n / (Nz - 1.);
    if (zpivot > 0.) {
      double u0 = log(1. + zmin / zpivot), u1 = log(1. + zmax / zpivot);
      z[n] = zpivot * (exp(u0 + (u1 - u0) * f) - 1.);
    } else {
      z[n] = zmin + (zmax - zmin) * f;
    }
  }
  z[0] = zmin;
  z[Nz - 1] = zmax;
}

/* Bin-averaged angular kernels, using exactly the expressions of
   covariances_real_binned_fullsky_nonlimber_w.c.
   type 0: w       (Pl,  clustering formula)
   type 1: gammat  (Pl2, galaxy-galaxy lensing formula)
   type 2: xi+     (G+)
   type 3: xi-     (G-)
   K is [Ntheta][LMAX]; entries with ell < lmin are set to zero. */
static void fastcov_angular_kernels(int type, int LMAX, double *theta, int Ntheta, double **K)
{
  double *Pmin = create_double_vector(0, LMAX + 1);
  double *Pmax = create_double_vector(0, LMAX + 1);
  double *dPmin = create_double_vector(0, LMAX + 1);
  double *dPmax = create_double_vector(0, LMAX + 1);
  for (int i = 0; i < Ntheta; i++) {
    double xmin = cos(theta[i]);
    double xmax = cos(theta[i + 1]);
    for (int l = 0; l < LMAX; l++) K[i][l] = 0.;
    if (type >= 2) {
      gsl_sf_legendre_Pl_deriv_array(LMAX, xmin, Pmin, dPmin);
      gsl_sf_legendre_Pl_deriv_array(LMAX, xmax, Pmax, dPmax);
    } else {
      gsl_sf_legendre_Pl_array(LMAX, xmin, Pmin);
      gsl_sf_legendre_Pl_array(LMAX, xmax, Pmax);
    }
    if (type == 0) K[i][0] = 1. / (4. * M_PI);
    for (int l = 1; l < LMAX; l++) {
      if (type == 0) {
        K[i][l] = 1. / (4. * M_PI) * (Pmin[l + 1] - Pmax[l + 1] - Pmin[l - 1] + Pmax[l - 1]) / (xmin - xmax);
      } else if (type == 1) {
        K[i][l] = (2. * l + 1) / (4. * M_PI * l * (l + 1) * (xmin - xmax))
          * ((l + 2. / (2 * l + 1.)) * (Pmin[l - 1] - Pmax[l - 1])
          + (2 - l) * (xmin * Pmin[l] - xmax * Pmax[l])
          - 2. / (2 * l + 1.) * (Pmin[l + 1] - Pmax[l + 1]));
      } else if (l >= 2) {
        double sgn = (type == 2) ? 1. : -1.;
        K[i][l] = (2. * l + 1) / (2. * M_PI * l * l * (l + 1) * (l + 1)) * (
          -l * (l - 1.) / 2 * (l + 2. / (2 * l + 1)) * (Pmin[l - 1] - Pmax[l - 1])
          - l * (l - 1.) * (2. - l) / 2 * (xmin * Pmin[l] - xmax * Pmax[l])
          + l * (l - 1.) / (2. * l + 1) * (Pmin[l + 1] - Pmax[l + 1])
          + (4 - l) * (dPmin[l] - dPmax[l])
          + (l + 2) * (xmin * dPmin[l - 1] - xmax * dPmax[l - 1] - Pmin[l - 1] + Pmax[l - 1])
          + sgn * 2 * (l - 1) * (xmin * dPmin[l] - xmax * dPmax[l] - Pmin[l] + Pmax[l])
          - sgn * 2 * (l + 2) * (dPmin[l - 1] - dPmax[l - 1])
          ) / (xmin - xmax);
      }
    }
  }
  free_double_vector(Pmin, 0, LMAX + 1);
  free_double_vector(Pmax, 0, LMAX + 1);
  free_double_vector(dPmin, 0, LMAX + 1);
  free_double_vector(dPmax, 0, LMAX + 1);
}

/* Band-projection matrix B[i][a] = sum_ell K[i][ell] h_a(ln ell) f(ell),
   where h_a are the linear-interpolation weights that interpol2d() uses on the
   Nell-node ln(ell) table, and f is the shear-shear high-ell taper
   (filter_cov_fourier) when taper != 0. CosmoCov's look-up tables return 0 for
   ell <= 1 (strict inequality on ln ell > 0), so ell starts at 2.
   B is stored row-major as [Ntheta][Nell]. */
static void fastcov_band_matrix(int type, int LMAX, int taper, double *theta, int Ntheta, int Nell, double *B)
{
  double **K = create_double_matrix(0, Ntheta - 1, 0, LMAX - 1);
  fastcov_angular_kernels(type, LMAX, theta, Ntheta, K);
  double logsmax = log(FASTCOV_LMAX_TAB);
  double ds = (logsmax - FASTCOV_LOG_LMIN) / (Nell - 1.);
  for (int i = 0; i < Ntheta * Nell; i++) B[i] = 0.;
  for (int l = 2; l < LMAX; l++) {
    double ll = log((double) l);
    if (!(ll > FASTCOV_LOG_LMIN && ll < logsmax)) continue;
    double t = (ll - FASTCOV_LOG_LMIN) / ds;
    int a = (int) floor(t);
    double dt = t - a;
    double f = 1.;
    if (taper) f = filter_cov_fourier(ll, 0., logsmax, log(4.e4));
    for (int i = 0; i < Ntheta; i++) {
      double kf = K[i][l] * f;
      B[i * Nell + a] += kf * (1. - dt);
      if (a + 1 < Nell) B[i * Nell + a + 1] += kf * dt;
    }
  }
  free_double_matrix(K, 0, Ntheta - 1, 0, LMAX - 1);
}
