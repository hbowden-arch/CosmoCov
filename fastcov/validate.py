#!/usr/bin/env python3
"""
Compare fastcov block files with stock CosmoCov block files.

  python validate.py --ref REF_OUTDIR --fast FAST_OUTDIR [--blocks 1 25 ...]

For every block file present in both directories (matched by the trailing
block number, so the ini 'filename' may differ), prints for the Gaussian
(column 8) and NG (column 9) parts:
  * the maximum of |fast - ref| / sqrt(ref_ii ref_jj) over the block, using the
    reference total covariance on the diagonal (a scale-aware error), and
  * the median and max relative error of NG on elements where |NG_ref| is
    above 1% of that scale.
If the reference directory holds every block, it also reports the
eigenvalues of C_ref^{-1} C_fast and the chi^2 change for a 1-sigma shift.
"""

import argparse
import glob
import os
import re
import warnings

import numpy as np


def load_dir(d):
    out = {}
    for f in glob.glob(os.path.join(d, "*_cov_Ntheta*_*")):
        m = re.search(r"_(\d+)$", f)
        if m and os.path.isfile(f):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = np.loadtxt(f, comments="#", ndmin=2)
            if d.shape[0] > 0 and d.shape[0] == int(round(np.sqrt(d.shape[0]))) ** 2:
                out[int(m.group(1))] = d  # skip files that are empty or still being written
    return out


def full_matrix(blocks, col):
    n = 1 + int(max(max(b[:, 0].max(), b[:, 1].max()) for b in blocks.values()))
    M = np.zeros((n, n))
    for b in blocks.values():
        i, j = b[:, 0].astype(int), b[:, 1].astype(int)
        M[i, j] = b[:, col]
        M[j, i] = b[:, col]
    return M


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True)
    p.add_argument("--fast", required=True)
    p.add_argument("--blocks", type=int, nargs="*", default=None)
    args = p.parse_args()

    ref = load_dir(args.ref)
    fast = load_dir(args.fast)
    ks = sorted(set(ref) & set(fast))
    if args.blocks:
        ks = [k for k in ks if k in args.blocks]
    if not ks:
        raise SystemExit("no common blocks found")

    # diagonal of the total covariance, from the fast run (complete)
    Mf = full_matrix(fast, 8) + full_matrix(fast, 9)
    diag = np.diag(Mf)

    print("%5s %-40s %12s %12s %12s %12s" % ("block", "file", "G scaled", "NG scaled", "NG med rel", "NG max rel"))
    for k in ks:
        r, f = ref[k], fast[k]
        i, j = r[:, 0].astype(int), r[:, 1].astype(int)
        scale = np.sqrt(diag[i] * diag[j])
        dg = np.max(np.abs(f[:, 8] - r[:, 8]) / scale)
        dn = np.max(np.abs(f[:, 9] - r[:, 9]) / scale)
        sig = np.abs(r[:, 9]) > 0.01 * scale
        if sig.any():
            rel = np.abs(f[sig, 9] / r[sig, 9] - 1)
            med, mx = np.median(rel), np.max(rel)
        else:
            med = mx = np.nan
        name = [os.path.basename(x) for x in glob.glob(os.path.join(args.ref, "*_%d" % k))][0]
        print("%5d %-40s %12.2e %12.2e %12.2e %12.2e" % (k, name[:40], dg, dn, med, mx))

    if set(ref) == set(fast):
        Cr = full_matrix(ref, 8) + full_matrix(ref, 9)
        Cf = Mf
        ev = np.linalg.eigvals(np.linalg.solve(Cr, Cf)).real
        print("eigenvalues of C_ref^-1 C_fast: min %.4f max %.4f" % (ev.min(), ev.max()))
        dv = np.sqrt(np.diag(Cr))
        chi_r = dv @ np.linalg.solve(Cr, dv)
        chi_f = dv @ np.linalg.solve(Cf, dv)
        print("chi^2 of a 1-sigma shift in every element: ref %.3f fast %.3f (rel %.2e)"
              % (chi_r, chi_f, chi_f / chi_r - 1))


if __name__ == "__main__":
    main()
