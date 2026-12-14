#!/usr/bin/env python3
"""
fastcov: fast 3x2pt real-space covariances for many survey areas and n(z),
built on the CosmoCov (Cibola edition) curved-sky code in this repository.

Every CosmoCov non-Gaussian (NG) integrand has the form

  Cov^NG_ijkl(l1,l2) = int dchi W_i W_j W_k W_l(chi) [ T(k1,k2;z)/(Omega chi^6)
                        + sigma_b^2(z)/chi^4 R_ij(k1,z) R_kl(k2,z) ]

so the expensive pieces (halo-model trispectrum T, SSC responses) are
tabulated once per cosmology on redshift slices (Stage 1, C program
``covs/cov_ng_tables``). A scenario (area, n(z), bias, n_gal, sigma_e) then needs

  * the Gaussian blocks and the Limber kernels from ``covs/cov_fastcov_inputs``
    (seconds), and
  * a weighted sum over slices, done here with numpy (seconds).

Area-only changes need no C run at all: Gaussian and connected NG scale as
1/area, and the SSC term is re-integrated with sigma_b^2(z; area) computed from
the tabulated linear power spectrum (idealized disk window, the CosmoCov
default when no footprint file is given).

Command line:
  python fastcov.py ng    --tables TABLE_DIR --inputs OUTDIR/fastcov_inputs
  python fastcov.py areas --tables TABLE_DIR --inputs OUTDIR/fastcov_inputs \
                          --areas 1000 2000 5000 --out sweep

Requires numpy and scipy.
"""

import argparse
import glob
import os
import sys

import numpy as np

DEG2_FULL_SKY = 41253.0  # value used by CosmoCov for f_sky = area/41253


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def read_meta(path):
    meta = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            meta[key.strip()] = val.strip()
    return meta


def _bin(directory, name, shape=None):
    arr = np.fromfile(os.path.join(directory, name + ".bin"), dtype="<f8")
    if shape is not None:
        arr = arr.reshape(shape)
    return arr


class NGTables:
    """Stage 1 tables: per-slice trispectrum, SSC responses, band matrices."""

    BAND_NAMES = ["B_xip_ss", "B_xim_ss", "B_gt", "B_xip_gs", "B_xim_gs",
                  "B_w", "B_w_cs", "B_xip_cs", "B_xim_cs"]

    def __init__(self, table_dir):
        self.dir = table_dir
        self.meta = read_meta(os.path.join(table_dir, "meta.txt"))
        m = self.meta
        self.nz = int(m["nz"])
        self.nell = int(m["nell"])
        self.ntheta = int(m["ntheta"])
        self.nchunk = int(m["nchunk"])
        self.area_conversion_factor = float(m["area_conversion_factor"])
        self.z = _bin(table_dir, "z")
        self.ell_nodes = _bin(table_dir, "ell_nodes")
        self.theta_edges = _bin(table_dir, "theta_edges")
        bg = _bin(table_dir, "background", (self.nz, 4))
        self.a, self.chi, self.fK, self.dchi_da = bg.T
        self.bands = {name: _bin(table_dir, name, (self.ntheta, self.nell))
                      for name in self.BAND_NAMES}

        # per-slice tables, possibly spread over several chunks
        self.T = np.full((self.nz, self.nell, self.nell), np.nan)
        self.dP = np.full((self.nz, self.nell), np.nan)
        self.Pd = np.full((self.nz, self.nell), np.nan)
        found = 0
        for ic in range(self.nchunk):
            tag = "%04d_of_%04d" % (ic, self.nchunk)
            fidx = os.path.join(table_dir, "slices_idx_%s.bin" % tag)
            if not os.path.exists(fidx):
                raise FileNotFoundError(
                    "Stage 1 chunk %d of %d is missing in %s (expected %s). "
                    "Run cov_ng_tables with --chunk %d %d."
                    % (ic, self.nchunk, table_dir, fidx, ic, self.nchunk))
            idx = np.fromfile(fidx, dtype="<f8").astype(int)
            n = len(idx)
            self.T[idx] = _bin(table_dir, "slices_T_" + tag, (n, self.nell, self.nell))
            self.dP[idx] = _bin(table_dir, "slices_dP_" + tag, (n, self.nell))
            self.Pd[idx] = _bin(table_dir, "slices_Pd_" + tag, (n, self.nell))
            found += n
        if found != self.nz or np.isnan(self.T).any():
            raise RuntimeError("Stage 1 tables in %s are incomplete" % table_dir)

        # CosmoCov's 20-node shear x shear grid (log interpolation emulation)
        self.nell_ss = int(m.get("nell_ss", 0))
        self.has_ss20 = self.nell_ss > 0
        if self.has_ss20:
            nss, nf = self.nell_ss, int(m["nell_ss_fine"])
            self.T20 = np.empty((self.nz, nss, nss))
            self.dP20 = np.empty((self.nz, nss))
            self.Pd20 = np.empty((self.nz, nss))
            for ic in range(self.nchunk):
                tag = "%04d_of_%04d" % (ic, self.nchunk)
                idx = np.fromfile(os.path.join(table_dir, "slices_idx_%s.bin" % tag), dtype="<f8").astype(int)
                n = len(idx)
                self.T20[idx] = _bin(table_dir, "slices_T20_" + tag, (n, nss, nss))
                self.dP20[idx] = _bin(table_dir, "slices_dP20_" + tag, (n, nss))
                self.Pd20[idx] = _bin(table_dir, "slices_Pd20_" + tag, (n, nss))
            self.bands_ss_fine = {1: _bin(table_dir, "B_xip_ss_fine", (self.ntheta, nf)),
                                  0: _bin(table_dir, "B_xim_ss_fine", (self.ntheta, nf))}
            # linear interpolation (in ln ell) from the coarse to the fine nodes,
            # identical to interpol2d() along one axis
            t = np.arange(nf) * (nss - 1.0) / (nf - 1.0)
            P = np.zeros((nf, nss))
            i = np.minimum(np.floor(t).astype(int), nss - 1)
            dt = t - i
            P[np.arange(nf), i] += 1.0 - dt
            ok = i + 1 < nss
            P[np.arange(nf)[ok], i[ok] + 1] += dt[ok]
            self.P_ss_fine = P

        # trapezoid weights in the grid variable u (u = ln(1+z/zpivot), or z
        # itself when zpivot <= 0), times dz/du and dchi/dz = a^2 dchi/da
        zpivot = float(m.get("zpivot", 0.0))
        if zpivot > 0:
            u = np.log1p(self.z / zpivot)
            dz_du = self.z + zpivot
        else:
            u = self.z
            dz_du = np.ones(self.nz)
        du = np.diff(u)
        w = np.zeros(self.nz)
        w[:-1] += 0.5 * du
        w[1:] += 0.5 * du
        self.wz = w * dz_du * self.a ** 2 * self.dchi_da

        # survey-variance ingredients (CosmoCov's a-grid for sigma_b^2)
        self.na_sv = int(m["na_sv"])
        sv = _bin(table_dir, "sv_a_chi", (self.na_sv, 2))
        self.sv_a, self.sv_chi = sv.T
        self.sv_k = _bin(table_dir, "sv_k")
        self.sv_plin = _bin(table_dir, "sv_plin", (self.na_sv, len(self.sv_k)))
        self.sigma_b2_ref = _bin(table_dir, "sigma_b2_ref")
        self.area_ref = float(m["area_ref"])
        self._sv_cache = {}

    def sigma_b2_disk(self, area_deg2):
        """sigma_b^2 on the slices for a circular (disk) footprint of the given
        area, reproducing covariances_3D.c:survey_variance without a footprint
        file: tabulated on CosmoCov's a-grid, then linearly interpolated."""
        key = float(area_deg2)
        if key in self._sv_cache:
            return self._sv_cache[key]
        from scipy.special import j1
        from scipy.integrate import simpson
        fsky = area_deg2 / DEG2_FULL_SKY
        lnk = np.log(self.sv_k)
        x = np.sqrt(4.0 * fsky) * self.sv_k[None, :] * self.sv_chi[:, None]
        win = (2.0 * j1(x) / x) ** 2
        integrand = self.sv_k[None, :] ** 2 / (2 * np.pi) * self.sv_plin * win
        table = simpson(integrand, x=lnk, axis=1)
        out = np.interp(self.a, self.sv_a, table)
        self._sv_cache[key] = out
        return out


class ScenarioInputs:
    """Stage 2 C outputs for one scenario (kernels, sigma_b^2, block list)."""

    def __init__(self, inputs_dir, tables):
        self.dir = inputs_dir
        self.meta = read_meta(os.path.join(inputs_dir, "meta.txt"))
        m = self.meta
        nz = tables.nz
        self.ns = int(m["source_nbin"])
        self.nl = int(m["lens_nbin"])
        self.area = float(m["area"])
        self.area_conversion_factor = float(m["area_conversion_factor"])
        self.ng = int(m["ng"])
        self.cng = int(m["cng"])
        self.uses_footprint = int(m["uses_footprint"])
        self.Wk = _bin(inputs_dir, "W_kappa", (self.ns, nz))
        self.Wg = _bin(inputs_dir, "W_gal", (self.nl, nz))
        self.bias = _bin(inputs_dir, "bias", (self.nl, nz))
        self.sigma_b2 = _bin(inputs_dir, "sigma_b2")
        if float(m.get("zmax_samples", 0)) > tables.z[-1] + 1e-6:
            print("fastcov: WARNING n(z) extend beyond the Stage 1 zmax=%g; NG truncated"
                  % tables.z[-1], file=sys.stderr)
        self.blocks = []
        with open(os.path.join(inputs_dir, "blocks.txt")) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                p = line.split()
                self.blocks.append(dict(
                    k=int(p[0]), type=p[1], z=[int(v) for v in p[2:6]],
                    pm1=int(p[6]), pm2=int(p[7]), ng_allowed=int(p[8]),
                    amin=float(p[9]), amax=float(p[10]), file=p[11]))


# --------------------------------------------------------------------------
# NG assembly
# --------------------------------------------------------------------------

def _block_ingredients(blk, tab, inp):
    """Kernel product (per slice), SSC response coefficients and band
    matrices for one block, following covariances_fourier.c."""
    t = blk["type"]
    z1, z2, z3, z4 = blk["z"]
    Wk, Wg, b = inp.Wk, inp.Wg, inp.bias
    B = tab.bands
    xi_ss = {1: B["B_xip_ss"], 0: B["B_xim_ss"]}
    xi_gs = {1: B["B_xip_gs"], 0: B["B_xim_gs"]}
    xi_cs = {1: B["B_xip_cs"], 0: B["B_xim_cs"]}
    zero = np.zeros(tab.nz)
    if t == "ssss":
        W = Wk[z1] * Wk[z2] * Wk[z3] * Wk[z4]
        c1, c2 = zero, zero
        B1, B2 = xi_ss[blk["pm1"]], xi_ss[blk["pm2"]]
    elif t == "llll":
        W = Wg[z1] * Wg[z2] * Wg[z3] * Wg[z4]
        c1, c2 = 2 * b[z1], 2 * b[z3]
        B1, B2 = B["B_w"], B["B_w"]
    elif t == "lsls":
        W = Wg[z1] * Wk[z2] * Wg[z3] * Wk[z4]
        c1, c2 = b[z1], b[z3]
        B1, B2 = B["B_gt"], B["B_gt"]
    elif t == "lsss":
        W = Wg[z1] * Wk[z2] * Wk[z3] * Wk[z4]
        c1, c2 = b[z1], zero
        B1, B2 = B["B_gt"], xi_gs[blk["pm2"]]
    elif t == "llss":
        W = Wg[z1] * Wg[z2] * Wk[z3] * Wk[z4]
        c1, c2 = 2 * b[z1], zero
        B1, B2 = B["B_w_cs"], xi_cs[blk["pm2"]]
    elif t == "llls":
        W = Wg[z1] * Wg[z2] * Wg[z3] * Wk[z4]
        c1, c2 = 2 * b[z1], b[z3]
        B1, B2 = B["B_w"], B["B_gt"]
    else:
        raise ValueError("unknown block type %s" % t)
    W = W * tab.dchi_da  # CosmoCov's 'weights', tested for > 0
    inside = (tab.a >= blk["amin"]) & (tab.a <= blk["amax"]) & (W > 0)
    cw = np.where(inside, W / tab.dchi_da * tab.wz, 0.0)
    return cw, c1, c2, B1, B2


def _ng_block_ss_log(blk, tab, cw, sigma_b2, area, include_cng):
    """Shear x shear NG emulating bin_cov_NG_shear_shear_tomo: the slice sum is
    done on CosmoCov's 20-node ln(ell) grid, log(Cov) is interpolated
    bilinearly onto a fine grid, exponentiated and projected. Returns None if
    the table is not strictly positive (log undefined)."""
    nz = np.nonzero(cw)[0]
    cwn = cw[nz]
    cng20 = np.tensordot(cwn, tab.T20[nz], axes=(0, 0)) / (area * tab.area_conversion_factor)
    if not include_cng:
        cng20 = np.zeros_like(cng20)
    R = tab.dP20[nz]
    ssc20 = np.einsum("n,na,nb->ab", cwn * sigma_b2[nz], R, R)
    tot20 = cng20 + ssc20
    if np.any(tot20 <= 0) or (include_cng and np.any(cng20 <= 0)):
        return None
    P = tab.P_ss_fine
    B1 = tab.bands_ss_fine[blk["pm1"]]
    B2 = tab.bands_ss_fine[blk["pm2"]]
    tot = B1 @ np.exp(P @ np.log(tot20) @ P.T) @ B2.T
    if include_cng:
        cng = B1 @ np.exp(P @ np.log(cng20) @ P.T) @ B2.T
    else:
        cng = np.zeros_like(tot)
    return cng, tot - cng


def ng_block(blk, tab, inp, sigma_b2, area, include_cng=True, ss_interp="cosmocov"):
    """Return (cNG, SSC) theta x theta matrices for one block.

    ss_interp: 'cosmocov' reproduces CosmoCov's 20-node log interpolation for
    shear x shear blocks (default when the tables contain it); 'linear' uses
    the 40-node linear interpolation of all other block types. For shear x
    shear in 'cosmocov' mode the cNG/SSC split is approximate (cNG is
    log-interpolated on its own; SSC is the remainder of the total)."""
    cw, c1, c2, B1, B2 = _block_ingredients(blk, tab, inp)
    if blk["type"] == "ssss" and ss_interp == "cosmocov" and tab.has_ss20 and np.any(cw):
        res = _ng_block_ss_log(blk, tab, cw, sigma_b2, area, include_cng)
        if res is not None:
            return res
        print("fastcov: block %d has a non-positive NG table; using linear interpolation" % blk["k"],
              file=sys.stderr)
    nz = np.nonzero(cw)[0]
    nt = tab.ntheta
    if len(nz) == 0:
        return np.zeros((nt, nt)), np.zeros((nt, nt))
    cw = cw[nz]
    if include_cng:
        Tsum = np.tensordot(cw, tab.T[nz], axes=(0, 0))
        Tsum /= area * tab.area_conversion_factor
        cng = B1 @ Tsum @ B2.T
    else:
        cng = np.zeros((nt, nt))
    R1 = tab.dP[nz] - c1[nz, None] * tab.Pd[nz]
    R2 = tab.dP[nz] - c2[nz, None] * tab.Pd[nz]
    S = np.einsum("n,na,nb->ab", cw * sigma_b2[nz], R1, R2)
    ssc = B1 @ S @ B2.T
    return cng, ssc


def read_block_file(path):
    data = np.loadtxt(path, comments="#")
    return data


class FastCov:
    """Covariance of one scenario, split into Gaussian, connected NG and SSC.

    Matrices are in CosmoCov's data-vector ordering (see the order_* files)."""

    def __init__(self, tables, inputs):
        self.tab = tables if isinstance(tables, NGTables) else NGTables(tables)
        self.inp = inputs if isinstance(inputs, ScenarioInputs) else ScenarioInputs(inputs, self.tab)
        self._gauss = None

    # ---- Gaussian part, read from the blocks written by cov_fastcov_inputs
    def gaussian_blocks(self):
        if self._gauss is None:
            self._gauss = {}
            for blk in self.inp.blocks:
                d = read_block_file(blk["file"])
                self._gauss[blk["k"]] = d
        return self._gauss

    def _ndata(self):
        n = 0
        for d in self.gaussian_blocks().values():
            n = max(n, int(d[:, 0].max()) + 1, int(d[:, 1].max()) + 1)
        return n

    def compute(self, area=None, sigma_b2=None, include_cng=None, ss_interp="cosmocov"):
        """Return dict with full matrices 'gauss', 'cng', 'ssc', 'total'.

        area:      survey area in deg^2; default is the scenario ini's area.
                   Gaussian and cNG are rescaled by area_ini/area; SSC uses
                   sigma_b^2 for a disk of that area unless sigma_b2 is given.
        sigma_b2:  optional array on the Stage 1 slices (e.g. from a mask).
        ss_interp: 'cosmocov' (default) or 'linear', see ng_block().
        """
        inp, tab = self.inp, self.tab
        area0 = inp.area
        if area is None:
            area = area0
        if sigma_b2 is None:
            if area == area0:
                sigma_b2 = inp.sigma_b2
            elif inp.uses_footprint:
                raise ValueError("the scenario uses a footprint file; give sigma_b2 for the new area explicitly")
            else:
                sigma_b2 = tab.sigma_b2_disk(area)
        if include_cng is None:
            include_cng = bool(inp.cng)
        scale_g = area0 / area
        n = self._ndata()
        G = np.zeros((n, n))
        C = np.zeros((n, n))
        S = np.zeros((n, n))
        nt = tab.ntheta
        per_block = {}
        for blk in inp.blocks:
            d = self.gaussian_blocks()[blk["k"]]
            i = d[:, 0].astype(int).reshape(nt, nt)
            j = d[:, 1].astype(int).reshape(nt, nt)
            g = d[:, 8].reshape(nt, nt) * scale_g
            if inp.ng and blk["ng_allowed"]:
                cng, ssc = ng_block(blk, tab, inp, sigma_b2, area, include_cng, ss_interp)
            else:
                cng, ssc = np.zeros((nt, nt)), np.zeros((nt, nt))
            per_block[blk["k"]] = (g, cng, ssc)
            for M, v in ((G, g), (C, cng), (S, ssc)):
                M[i, j] = v
                M[j, i] = v
        return dict(gauss=G, cng=C, ssc=S, total=G + C + S, area=area,
                    sigma_b2=sigma_b2, blocks=per_block)

    def write_blocks(self, result, outdir=None, suffix=""):
        """Write CosmoCov-format block files (Gaussian in column 8, NG in
        column 9) so existing tools (cat output/t* ; plot.py) keep working."""
        nt = self.tab.ntheta
        for blk in self.inp.blocks:
            d = self.gaussian_blocks()[blk["k"]].copy()
            g, cng, ssc = result["blocks"][blk["k"]]
            d[:, 8] = g.ravel()
            d[:, 9] = (cng + ssc).ravel()
            src = blk["file"]
            with open(src) as f:
                header = [l for l in f if l.startswith("#")]
            dst = src if outdir is None else os.path.join(outdir, os.path.basename(src))
            dst = dst + suffix
            if outdir is not None:
                os.makedirs(outdir, exist_ok=True)
            with open(dst, "w") as f:
                f.write("".join(header))
                f.write("# fastcov: column 9 = connected NG + SSC from per-slice tables, area = %g deg^2\n"
                        % result["area"])
                for row in d:
                    f.write("%d %d %e %e %d %d %d %d %e %e\n" % (
                        row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8], row[9]))

    @staticmethod
    def save_npz(result, path):
        np.savez(path, gauss=result["gauss"], cng=result["cng"], ssc=result["ssc"],
                 total=result["total"], area=result["area"], sigma_b2=result["sigma_b2"])


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ng = sub.add_parser("ng", help="add NG to the Gaussian blocks of one scenario")
    p_ng.add_argument("--tables", required=True, help="Stage 1 table directory")
    p_ng.add_argument("--inputs", required=True, help="<outdir>/fastcov_inputs written by cov_fastcov_inputs")
    p_ng.add_argument("--outdir", default=None,
                      help="write block files here (default: overwrite the Gaussian blocks in place)")
    p_ng.add_argument("--npz", default=None, help="also save full matrices (gauss, cng, ssc, total) to this .npz")
    p_ng.add_argument("--ss-interp", default="cosmocov", choices=["cosmocov", "linear"],
                      help="shear x shear NG interpolation (default: reproduce CosmoCov)")

    p_ar = sub.add_parser("areas", help="area sweep with fixed n(z), no C run needed")
    p_ar.add_argument("--tables", required=True)
    p_ar.add_argument("--inputs", required=True)
    p_ar.add_argument("--areas", required=True, type=float, nargs="+", help="areas in deg^2")
    p_ar.add_argument("--out", required=True, help="output prefix; writes <out>_A<area>.npz")
    p_ar.add_argument("--blocks", action="store_true", help="also write CosmoCov-format block files per area")
    p_ar.add_argument("--ss-interp", default="cosmocov", choices=["cosmocov", "linear"])

    args = p.parse_args(argv)
    fc = FastCov(args.tables, args.inputs)
    if args.cmd == "ng":
        res = fc.compute(ss_interp=args.ss_interp)
        fc.write_blocks(res, outdir=args.outdir)
        if args.npz:
            fc.save_npz(res, args.npz)
        print("fastcov: wrote %d blocks (area %g deg^2)" % (len(fc.inp.blocks), res["area"]))
    elif args.cmd == "areas":
        for A in args.areas:
            res = fc.compute(area=A, ss_interp=args.ss_interp)
            tag = ("%g" % A).replace(".", "p")
            fc.save_npz(res, "%s_A%s.npz" % (args.out, tag))
            if args.blocks:
                fc.write_blocks(res, outdir="%s_A%s_blocks" % (args.out, tag))
            print("fastcov: area %g deg^2 done" % A)


if __name__ == "__main__":
    main()
