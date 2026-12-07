"""aspire_test.py - the trained networks on the ASPIRE measured pressures (real wind-tunnel Cp; no training).

Run:   py aspire_test.py --selftest   (checks of the reader and the tap maths on made-up data; needs no data files)
       py aspire_test.py              (the saved v2 networks on data\\aspire_cp.csv; minutes)
       py aspire_test.py --net v1     (the same for the v1 networks of 30 Nov 2026; file names then have no _v2)
       py aspire_test.py --finetune   (FINE-TUNING on ASPIRE, Fix 1 of 5 Dec 2026; see below; about an hour on a processor)
       py aspire_test.py --finetune --net v2nc   (the same, starting from the Ncrit ensemble of ml_cohort.py --placement-net-ncrit)
       py aspire_test.py --coverage   (COVERAGE CHECK of both error bands from the saved result files; no networks, seconds)
       py aspire_test.py --tunnel run1.csv [run2.csv ...] --foil my_foil.dat [--no-ncrit] [--chord-mm 150]
                                      (TUNNEL TEST of one foil from wind_tunnel_twin.py recordings; see below)
       py aspire_test.py --selftest --with-xfoil   (also the Ncrit fit end to end with real XFOIL, about a minute)
       py aspire_test.py --paper-figs   (PUBLICATION GRAPHS of the ML results from the saved result files: error vs taps,
                                      methods with 95% intervals, spread over airfoils, error vs shape, layouts, CN/CM,
                                      error band, fitted angle, ASPIRE; PDF + PNG + the numbers as CSV in
                                      data\\ml_out\\paper_figs; nothing trained, no XFOIL, seconds)
       options: --scheme logical (default) or random, the split the networks were trained on

COVERAGE CHECK (--coverage): does each error band hold as often as claimed? Simulated band (factor x spread, factor from
the validation airfoils): coverage per test split and tap band, and at the levels 50-95% (reliability curve), from
placement_net_results_<split>[_rescore].csv. Real-air band: per airfoil (left out in turn), per tap band, on the airfoils
outside the training range, and the small-sample corrected band with airfoils as the units, from aspire_test_<split>.csv.
Every 95% interval resamples WHOLE AIRFOILS (the rows of one airfoil are not independent). Writes coverage_<split>.csv and
coverage_<split>.png.

TUNNEL TEST (--tunnel): the recordings of ONE foil (sealed CSV files of wind_tunnel_twin.py; a changed file is refused).
Settled frames are grouped into settings (angle, speed), averaged per tap, corrected to free air with the twin's own
Allen-Vincenti functions and made incompressible-equivalent. Then: (1) Ncrit and the angle offset alpha0 fitted to the
taps with XFOIL on THIS foil (xfoil_core.py, unchanged; skipped with --no-ncrit), with a 95% interval, the turbulence
level by Mack, and the transfer test to any other foil already fitted (Ncrit is a tunnel property, alpha0 is not);
(2) the network given k taps (random layouts, and the model's own placement from py ml_cohort.py --placement-for
mapped to the nearest EXISTING taps) and scored on the taps it was NOT given, against its physics start curve and XFOIL
with a fitted angle; (3) both error bands checked on this foil; (4) CN and CM of the twin, the network and the balance.
Nothing is trained. Writes data\\ml_out\\tunnel\\<foil>_settings.csv, _layouts.csv, _ncrit.npz and <foil>.png.

FINE-TUNING (--finetune, 5 Dec 2026): the saved networks (--net, default v2) continue training for FT_STEPS steps at a
small step size on the measured ASPIRE taps of the MAIN group (Re 1e5-5e5, -5..30 deg). Every step mixes FT_BATCH_ASPIRE
ASPIRE samples (an airfoil drawn first, every airfoil equally often, then one of its cases and one of FT_LAYOUTS given-tap
layouts; the error is chord-weighted at ALL its real taps, read along the surface) with FT_BATCH_XFOIL rows of the XFOIL
data each network was trained on (same layouts, noise and rules as its first training), so it does not forget XFOIL.
The settings are fixed in advance, not tuned on the result. HONEST SCORE: leave one airfoil out. For each airfoil the
networks are fine-tuned on the OTHER airfoils only and score that airfoil's layouts (the same layouts and scoring as the
plain run, so the plain network's numbers are reproduced next to them); airfoils with no main-group case are scored by
the networks fine-tuned on all. All tables, the result file aspire_test_<split>_<net>ft.csv and the real-air band
aspire_calib_<split>_<net>ft.npz come from these out-of-fold predictions. Then the networks fine-tuned on ALL airfoils
are saved as placement_net_<split>_<net>ft.pt ONLY IF the pooled error at 16 random taps drops and the 95% interval of
the drop, resampling whole AIRFOILS, lies below 0 (--ft-save-anyway saves them regardless, for inspection), and are then
scored on the XFOIL test sets (ml_cohort.py --placement-net-rescore, which also stores their XFOIL error-band factor). A
version ending in ft is never scored on ASPIRE again by the plain run: that would be in-sample.

WHY: ml_cohort.py scores everything on XFOIL curves. Here the saved networks get REAL wind-tunnel tap readings and are
scored on the taps they were NOT given (withheld taps), chord-weighted as in ml_cohort.py, per chord region, with 95%
confidence intervals. The same is done for the XFOIL curve of that shape at the given angle, for the XFOIL curve whose
angle best matches the same given taps (a classic twin's angle calibration) and for the network's physics start curve,
so the tables show how far real air is from XFOIL, how much of that is only a wrong angle, and how much of the rest the
taps let the network close. The error band is recalibrated on these real errors (checked leaving one airfoil out). Most ASPIRE shapes are UIUC TRAINING airfoils (as XFOIL data only): this is a
simulation-to-real check, not a test on new shapes. By the project rule ASPIRE data tunes the method and is never a
reported test.

Uses the network, panel-method and scoring code of ml_cohort.py (imported, not copied).
Reads: data\\aspire_cp.csv (from aspire_to_csv.py), data\\ml_out\\placement\\placement_net_<split>.pt (from
ml_cohort.py --placement-net), data\\xfoil_out\\dataset_uiuc.npz, data\\ml_splits.csv, the UIUC shape files.
Writes: data\\ml_out\\placement\\aspire_test_<split>.csv, aspire_calib_<split>.npz (the error band recalibrated on real
data, for the tunnel test and the twin) and aspire_*.png; adds the ASPIRE shapes to
data\\ml_out\\panel_cache.npz (as ml_cohort.py does). Changes no file of the training run.
"""
import argparse
import copy
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import ml_cohort as mc
from ml_cohort import (ALPHA_BANDS, ALPHA_EDGES, CAND, CHORD_MM, MIN_THICKNESS_MM, NET_FILES, NET_VERSION, NX, PLACE_DIR,
                       SEED, TAP_COUNTS, TAP_SPACING_MM, load_nets, load_torch, md, net_parts, net_predict, panel_table,
                       read_contour, repanel, shape_path, trapz)


ASPIRE_CSV = Path("data/aspire_cp.csv")
ASPIRE_MAP = {                                     # ASPIRE airfoil name -> UIUC shape file (names compared 01 Dec 2026)
    "Eppler 387": "e387", "NACA 4412": "naca4412", "S8036": "s8036", "NACA 2415": "naca2415", "LA2573a": "la2573a",
    "NACA 65-410": "naca65410", "VR-7": "vr7", "VR-12": "vr12",
    "GA(W)-1 Low Speed Airfoil": "ls417",          # GA(W)-1 = NASA LS(1)-0417: from general knowledge, NOT checked against a source
}
ASPIRE_RE_MAIN = (1.0e5, 5.0e5)                    # Re of the XFOIL training data: the main result
ASPIRE_RE_SIDE = (5.0e4, 6.0e5)                    # Re reported separately as 'outside' (the network never saw it)
ASPIRE_ALPHA = (-5.0, 30.0)                        # angles of the training data; others are 'outside'
ASPIRE_MACH_MAX = 0.3                              # above this the air is compressible: case left out
ASPIRE_KS = (8, 16)                                # the random layouts of the main tables (as in the earlier runs)
ASPIRE_DRAWS = 5                                   # random layouts per case for those two counts
ASPIRE_SWEEP_DRAWS = 3                             # random layouts per case for every other count (1..33): the real-data
                                                   # "how many taps" check
MAIN_LAYOUTS = ("half", "random8", "random16")     # layouts of the main tables and of the error band
ASPIRE_SUSPECT_SLOPE = 0.85                        # data rule: an airfoil whose measured lift slope is below this times
ASPIRE_SUSPECT_ERR = 2.0                           # XFOIL's AND whose XFOIL-fit error on BOTH surfaces is above this times
                                                   # the median of the other airfoils' is called SUSPECT: its data do not
                                                   # behave like a 2-D airfoil of that shape. It is left out of the error-band
                                                   # fit (both bands are printed) and listed; it stays in every other table.
ASPIRE_TARGETS = (0.1, 0.05, 0.03)                 # chord-weighted Cp error targets of the real-data tap-count check
ASPIRE_AMB_X = (0.005, 0.05)                       # SURFACE-AMBIGUOUS nose points (data digitized from Cp-vs-x graphs: near
ASPIRE_AMB_CP = 0.5                                # the nose the surface of a point cannot be read from x). A point labelled
ASPIRE_AMB_ALPHA = 2.0                             # upper at x/c in ASPIRE_AMB_X with Cp > ASPIRE_AMB_CP at alpha >= 2 deg
                                                   # (lower, at alpha <= -2 deg) is a near-stagnation value on the surface
                                                   # that must be in suction there; and a leading-edge point (x < 0.005)
                                                   # listed on BOTH surfaces with the same Cp has no surface. Both kinds
                                                   # are left out of input and scoring and counted (01 Dec 2026: of the
                                                   # airfoils used here, only NACA 2415 has the first kind
                                                   # in the attached-flow range: 6 points at x = 0.02)
ASPIRE_MIN_HELD = 4                                # a layout is scored only if at least this many taps are withheld
ASPIRE_XFOIL_DA = 1.0                              # deg: XFOIL curves are interpolated between angles at most this far apart
ASPIRE_SURF_SHARE = 1 / 3                          # random layouts: at least this share of the taps on EACH surface (the
                                                   # tunnel foil has 22 + 11); fewer only if a surface has fewer usable taps
ASPIRE_FIT_SPAN = 8.0                              # deg: 'XFOIL, fitted angle' searches the stored XFOIL angles within this
                                                   # range of the given angle (0.5 deg steps, as stored)
ASPIRE_REGIONS = (0.0, 0.002, 0.02, 0.25, 1.0001)  # x/c edges of the chord regions in the region table
ASPIRE_REGION_NAMES = ("stagnation zone x<0.2%", "nose 0.2-2%", "2-25%", "25-100%")
ASPIRE_ARC_PANELS = 400                            # points of the spline used to measure distance along the surface
ASPIRE_CHECK_ALPHA = 4.0                           # data check: at this angle and above the upper surface should suck more
ASPIRE_SLOPE_ALPHA = (-2.0, 8.0)                   # data check: angles for the lift-curve slope (attached flow)
COV_LEVELS = (0.5, 0.7, 0.8, 0.9, 0.95)             # nominal coverages of the reliability curve
COV_TAP_BANDS = ((1, 5), (6, 10), (11, 20), (21, 33))   # tap-count bands of the coverage tables
VAL_SPLITS_ML, TEST_SPLITS_ML = ("val", "val_uiuc"), ("test", "test_thick", "test_camber", "test_uiuc")   # as ml_data.py
ASPIRE_BOOT = 2000                                 # bootstrap resamples (whole cases) for the 95% confidence intervals
ASPIRE_COVER = 0.90                                # share of layouts the recalibrated error band should cover
ASPIRE_SCATTER_X = 0.10                            # scatter estimate uses taps at x/c >= this only (Cp is smooth there)
METHODS = (("xfoil", "XFOIL, given angle"), ("xfoilfit", "XFOIL, fitted angle"), ("start", "start curve"),
           ("net", "network"))
FT_STEPS = 400                                     # --finetune: training steps per network (option --ft-steps). FIXED
                                                   # BEFORE any fine-tuning result was seen (5 Dec 2026); not tuned on it
FT_LR = 1e-4                                       # step size of the AdamW optimiser (the networks started at 1e-3)
FT_BATCH_ASPIRE = 256                              # ASPIRE samples per step
FT_BATCH_XFOIL = 2048                              # XFOIL rows per step (ml_cohort.MLP_BATCH, as in the first training)
FT_W_XFOIL = 1.0                                   # weight of the XFOIL error next to the ASPIRE error
FT_LAYOUTS = 64                                    # given-tap layouts drawn once per ASPIRE case (counts 1..33 where the
                                                   # case has enough usable taps; both surfaces, as surface_layout)
FT_BOOT = 2000                                     # bootstrap resamples of whole AIRFOILS for the fine-tuning decision


def aspire_cases(path):
    """data\\aspire_cp.csv -> (list of cases, table of left-out cases with the reason). Each case: case id, airfoil,
    source, alpha, mach, re, and per surface the tap x (ascending) and Cp. Checks: aspire_to_csv.py writes each case
    upper TE -> LE -> lower TE, so 'top' x must not rise and 'bottom' x must not fall in file order; x must lie in
    [-0.01, 1.01]; at least 3 taps per surface. Taps at the same x on one surface are averaged (counted)."""
    d = pd.read_csv(path)
    need = {"case", "airfoil", "source", "alpha", "mach", "re", "surface", "x", "cp"}
    if not need <= set(d.columns):
        raise SystemExit(f"{path}: columns {sorted(need - set(d.columns))} missing")
    cases, out = [], []
    for cid, g in d.groupby("case", sort=True):
        info = dict(case=int(cid), airfoil=str(g.airfoil.iloc[0]), source=str(g.source.iloc[0]), alpha=float(g.alpha.iloc[0]),
                    mach=float(g.mach.iloc[0]), re=float(g.re.iloc[0]))
        why, merged = None, 0
        if not (np.isfinite(g.x).all() and np.isfinite(g.cp).all()):
            why = "non-numeric x or Cp"
        elif g.x.min() < -0.01 or g.x.max() > 1.01:
            why = f"x outside [-0.01, 1.01] ({g.x.min():.3f} to {g.x.max():.3f})"
        surf = {}
        for s, sign in (("top", -1), ("bottom", 1)):
            h = g[g.surface == s]
            if why is None and (np.diff(h.x.to_numpy()) * sign < -1e-9).any():
                why = f"'{s}' taps not in the expected file order"
        amb = ambiguous_points(g, info["alpha"])
        g = g[~amb]
        for s in ("top", "bottom"):
            h = g[g.surface == s]
            m = h.groupby("x", sort=True).cp.mean()
            merged += len(h) - len(m)
            surf[s] = (m.index.to_numpy(np.float64), m.to_numpy(np.float64))
        if why is None and min(len(surf["top"][0]), len(surf["bottom"][0])) < 3:
            why = "fewer than 3 taps on a surface"
        if why is not None:
            out.append({**info, "reason": why})
            continue
        cases.append({**info, "x_up": surf["top"][0], "cp_up": surf["top"][1], "x_lo": surf["bottom"][0],
                      "cp_lo": surf["bottom"][1], "merged": merged, "ambiguous": int(amb.sum())})
    return cases, pd.DataFrame(out, columns=["case", "airfoil", "source", "alpha", "mach", "re", "reason"])


def ambiguous_points(g, alpha):
    """Rows of one case (columns surface, x, cp) whose surface cannot be trusted -> boolean mask (see ASPIRE_AMB_X)."""
    x, cp, top = g.x.to_numpy(), g.cp.to_numpy(), (g.surface == "top").to_numpy()
    lo, hi = ASPIRE_AMB_X
    band = (x >= lo) & (x <= hi) & (cp > ASPIRE_AMB_CP)
    amb = band & ((top & (alpha >= ASPIRE_AMB_ALPHA)) | (~top & (alpha <= -ASPIRE_AMB_ALPHA)))
    # a leading-edge point listed on BOTH surfaces = the same x AND the same Cp in both lists (one point written twice);
    # two taps at the same x with different Cp are two real taps and are kept
    le_top = {(round(a, 9), round(b, 6)) for a, b in zip(x[top & (x < lo)], cp[top & (x < lo)])}
    le_bot = {(round(a, 9), round(b, 6)) for a, b in zip(x[~top & (x < lo)], cp[~top & (x < lo)])}
    both = le_top & le_bot
    amb |= np.array([(x[i] < lo) and ((round(x[i], 9), round(cp[i], 6)) in both) for i in range(len(x))], dtype=bool)
    return amb


def aspire_snap(x, upper, xg):
    """Taps of one surface -> (grid index 0..99 of the nearest CANDIDATE point, distance in chords, usable). Candidates
    exclude the leading- and trailing-edge points, as for every layout in this script. If several taps snap to one
    point only the nearest is usable as a network input (the others can still be withheld and scored)."""
    pts = np.arange(1, NX - 1)
    j = pts[np.abs(np.asarray(x)[:, None] - xg[pts][None, :]).argmin(axis=1)]
    dist = np.abs(np.asarray(x) - xg[j])
    use = np.zeros(len(j), dtype=bool)
    for k in np.unique(j):
        same = np.flatnonzero(j == k)
        use[same[dist[same].argmin()]] = True
    return j + (0 if upper else NX), dist, use


def curve_at(curve, xg, x_up, x_lo, arc=None):
    """A stored 100-point curve (50 upper, 50 lower, each from x = 0 to 1) read at tap positions. Without arc: linear
    in x. With arc (from arc_maps): linear in the DISTANCE ALONG THE SURFACE, which is the right measure at the nose,
    where the surface turns and x hardly changes while Cp changes fast; away from the nose both give nearly the same."""
    if arc is None:
        return np.interp(x_up, xg, curve[:NX]), np.interp(x_lo, xg, curve[NX:])
    (xu, su), (xl, sl) = arc
    return (np.interp(np.interp(x_up, xu, su), np.interp(xg, xu, su), curve[:NX]),
            np.interp(np.interp(x_lo, xl, sl), np.interp(xg, xl, sl), curve[NX:]))


def arc_maps(x, y, n=ASPIRE_ARC_PANELS):
    """Shape (as read_contour) -> ((x, s) upper, (x, s) lower): distance s along each surface from the leading edge
    (smallest x, as the stored grid splits) against x, on the same spline as the panel method. x is made
    non-decreasing (a surface that turns back slightly near the nose would otherwise give two s for one x)."""
    xn, yn, m = repanel(x, y, n)
    out = []
    for xs_, ys_ in ((xn[:m + 1][::-1], yn[:m + 1][::-1]), (xn[m:], yn[m:])):
        s_ = np.r_[0.0, np.cumsum(np.hypot(np.diff(xs_), np.diff(ys_)))]
        out.append((np.maximum.accumulate(xs_), s_))
    return tuple(out)


def upper_sucks_share(x_up, cp_up, x_lo, cp_lo, lo=0.05, hi=0.9):
    """Data check: share of upper taps (lo <= x <= hi, where both surfaces have taps) whose Cp is below the lower
    surface's Cp at the same x. At a clearly positive angle it should be near 1; well below 1 means swapped surface
    labels, a wrong angle sign, or a wrong shape. -> share or NaN."""
    lo_, hi_ = max(lo, x_lo.min()), min(hi, x_lo.max())
    k = (x_up >= lo_) & (x_up <= hi_)
    if k.sum() < 3:
        return np.nan
    return float((cp_up[k] < np.interp(x_up[k], x_lo, cp_lo)).mean())


def taps_cn(x_up, cp_up, x_lo, cp_lo):
    """Normal-force coefficient from tap values alone (trapezoids between the taps of each surface, nothing added
    beyond the first and last tap). Measured and predicted values are integrated the SAME way, so they compare."""
    return float(trapz(cp_lo, x_lo) - trapz(cp_up, x_up))




def aspire_xfoil(z_af, z_re, z_al, z_cp, name, re, alpha):
    """XFOIL curve of one UIUC airfoil at the stored Re nearest to re (in log) and the given angle, interpolated between
    the two nearest stored angles (at most ASPIRE_XFOIL_DA apart). -> (curve or None, Re used)."""
    rows = np.flatnonzero(z_af == name)
    if len(rows) == 0:
        return None, np.nan
    res = np.unique(z_re[rows])
    r_use = float(res[np.abs(np.log(res) - np.log(re)).argmin()])
    rows = rows[z_re[rows] == r_use]
    rows = rows[np.argsort(z_al[rows])]
    a = z_al[rows]
    k = np.searchsorted(a, alpha)
    if 0 < k < len(a) and a[k] - a[k - 1] <= ASPIRE_XFOIL_DA + 1e-9:
        w = (alpha - a[k - 1]) / (a[k] - a[k - 1])
        return (1 - w) * z_cp[rows[k - 1]] + w * z_cp[rows[k]], r_use
    near = np.flatnonzero(np.abs(a - alpha) < 1e-6)
    return (z_cp[rows[near[0]]].astype(np.float64), r_use) if len(near) else (None, r_use)


def xfoil_fit(alphas, curves, xg, x_up, y_up, x_lo, y_lo, alpha, span=ASPIRE_FIT_SPAN, arc=None):
    """'XFOIL, fitted angle': of the stored XFOIL curves (one airfoil, one Re) within +-span of the given angle, the one
    that best matches the GIVEN taps (least squares) - the classic calibration a digital twin does with its angle offset.
    It uses the same taps as the network. -> (curve or None, its angle)."""
    ok = np.flatnonzero(np.abs(alphas - alpha) <= span + 1e-9)
    if len(ok) == 0 or len(x_up) + len(x_lo) == 0:
        return None, np.nan
    best, best_e = None, np.inf
    for i in ok:
        pu, pl = curve_at(curves[i], xg, x_up, x_lo, arc)
        e = float(((pu - y_up) ** 2).sum() + ((pl - y_lo) ** 2).sum())
        if e < best_e:
            best, best_e = i, e
    return curves[best].astype(np.float64), float(alphas[best])


def cell_weights(x):
    """Chord share of each tap on ONE surface: the stretch from the midpoint to its left neighbour (or x = 0) to the
    midpoint to its right neighbour (or x = 1). The weights of a surface sum to 1, so each mm of chord counts equally,
    as in the chord-fair error of ml_cohort.py. x must be ascending."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return x
    edges = np.r_[0.0, 0.5 * (x[:-1] + x[1:]), 1.0]
    return np.diff(np.clip(edges, 0.0, 1.0))


def surface_layout(rng, use_up, use_lo, k, share=ASPIRE_SURF_SHARE):
    """k taps from the usable ones (indices; upper and lower kept apart), at least ceil(share x k) on each surface where
    the surface has that many (1 tap: on either surface). -> sorted indices, or None if fewer than k are usable."""
    if len(use_up) + len(use_lo) < k:
        return None
    m = int(np.ceil(share * k)) if k >= 2 else 0
    nu, nl = min(m, len(use_up)), min(m, len(use_lo))
    pick = list(rng.choice(use_up, nu, replace=False)) + list(rng.choice(use_lo, nl, replace=False))
    rest = np.setdiff1d(np.r_[use_up, use_lo], pick)
    pick += list(rng.choice(rest, k - len(pick), replace=False))
    return np.sort(np.array(pick, dtype=int))


def tap_scatter(x, cp, x_min=ASPIRE_SCATTER_X):
    """Measurement scatter of one surface (Cp units): each inner tap (x >= x_min) minus the straight line through its two
    neighbours; for independent noise of size s that difference has spread s*sqrt(1 + a^2 + b^2) (a, b = the line's
    weights), so it is divided by that. Robust (median based). Real curvature of the Cp curve also counts, so this is an
    UPPER estimate of the noise. -> (estimate or NaN, number of taps used)."""
    x, cp = np.asarray(x, np.float64), np.asarray(cp, np.float64)
    keep = x >= x_min
    x, cp = x[keep], cp[keep]
    if len(x) < 5:
        return np.nan, 0
    a = (x[2:] - x[1:-1]) / (x[2:] - x[:-2])                 # weight of the left neighbour
    d = (cp[1:-1] - (a * cp[:-2] + (1 - a) * cp[2:])) / np.sqrt(1 + a ** 2 + (1 - a) ** 2)
    return float(1.4826 * np.median(np.abs(d))), len(d)


def conformal_q(scores, cover=ASPIRE_COVER, weights=None):
    """Split-conformal quantile: the ceil((n + 1) cover)-th smallest score (the largest if that is past n). With weights
    (e.g. 1 / layouts of the row's airfoil, so every AIRFOIL counts equally and one large data set cannot set the band):
    the smallest score whose cumulative weight share reaches cover (no finite-sample correction)."""
    s = np.asarray(scores, np.float64)
    if len(s) == 0:
        return np.nan
    if weights is None:
        s = np.sort(s)
        return float(s[min(len(s), int(np.ceil((len(s) + 1) * cover))) - 1])
    o = np.argsort(s)
    cw = np.cumsum(np.asarray(weights, np.float64)[o])
    return float(s[o][min(len(s) - 1, int(np.searchsorted(cw / cw[-1], cover - 1e-12)))])


def band_fit(err, spread, form, k0, weights=None):
    """Error band from real errors. form 'scale': band = k spread; form 'floor': band = sqrt((k0 spread)^2 + c^2),
    k0 = the factor from the XFOIL validation data, c = the XFOIL-to-real gap. -> the fitted parameter (k or c)."""
    if form == "scale":
        return conformal_q(err / np.maximum(spread, 1e-12), weights=weights)
    return conformal_q(np.sqrt(np.maximum(err ** 2 - (k0 * spread) ** 2, 0.0)), weights=weights)


def band_of(spread, form, p, k0):
    return p * spread if form == "scale" else np.sqrt((k0 * spread) ** 2 + p ** 2)


def boot_ci(case_ids, values, n_boot=ASPIRE_BOOT, seed=0):
    """95% confidence interval of an RMS over cases, resampling WHOLE cases (the layouts of one case are not
    independent). values: squared errors per row (NaN = not scored). -> (low, high)."""
    df = pd.DataFrame({"c": case_ids, "v": values}).dropna()
    if df.empty:
        return np.nan, np.nan
    g = df.groupby("c").v.agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng([SEED, 91, seed]).integers(0, len(g), (n_boot, len(g)))
    r = np.sqrt(s[idx].sum(axis=1) / n[idx].sum(axis=1))
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def boot_diff_ci(case_ids, a, b, n_boot=ASPIRE_BOOT, seed=1):
    """95% confidence interval of RMS(a) - RMS(b) over cases (same resamples for both). a, b: squared errors per row."""
    df = pd.DataFrame({"c": case_ids, "a": a, "b": b}).dropna()
    if df.empty:
        return np.nan, np.nan
    g = df.groupby("c").agg(sa=("a", "sum"), sb=("b", "sum"), n=("a", "count"))
    sa, sb, n = (g[k].to_numpy() for k in ("sa", "sb", "n"))
    idx = np.random.default_rng([SEED, 92, seed]).integers(0, len(g), (n_boot, len(g)))
    d = np.sqrt(sa[idx].sum(axis=1) / n[idx].sum(axis=1)) - np.sqrt(sb[idx].sum(axis=1) / n[idx].sum(axis=1))
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def airfoil_boot_diff(groups, a, b, n_boot=FT_BOOT, seed=0):
    """95% interval of RMS(a) - RMS(b) resampling WHOLE AIRFOILS (rows of one airfoil, and its cases, are not
    independent; a new airfoil is the unit the result is about). a, b: squared errors per row. -> (low, high)."""
    groups = np.asarray(groups)
    names = np.unique(groups)
    idx = [np.flatnonzero(groups == n) for n in names]
    rng = np.random.default_rng([SEED, 96, seed])
    d = np.empty(n_boot)
    for i in range(n_boot):
        rows = np.concatenate([idx[k] for k in rng.integers(0, len(names), len(names))])
        d[i] = np.sqrt(np.mean(a[rows])) - np.sqrt(np.mean(b[rows]))
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def ft_replay(scheme, st, replay_files):
    """--finetune: the XFOIL training rows each network keeps seeing, one set per Ncrit among the networks: Ncrit 9 =
    the files the networks were first trained on (ml_data.py's GEN_NPZ and UIUC_NPZ, or --replay FILE ...), any other
    Ncrit = the files stored with the networks by ml_cohort.py --placement-net-ncrit. The rows are read with
    ml_cohort.load, so the same audit and the same training labels apply. -> {ncrit: (curves, rows table, xg)}."""
    out = {}
    for nc in sorted(set(st["ncrit"])):
        if nc == mc.NCRIT_DATA:
            if replay_files:
                paths, got = mc.ncrit_files(replay_files)
                if got != nc:
                    raise SystemExit(f"--replay: the files hold Ncrit {got:g}, the networks were trained on Ncrit {nc:g}")
            else:
                paths = None
        else:
            stored = st["ncrit_files"].get(f"{nc:g}")
            if not stored:
                raise SystemExit(f"the networks include Ncrit {nc:g} but their file names no data file for it")
            paths = [tuple(v.split(":", 1)) for v in stored]
        print(f"\n[finetune] XFOIL rows kept in training for the Ncrit {nc:g} networks: " +
              (", ".join(str(p_) for _, p_ in paths) if paths else f"{md.GEN_NPZ}, {md.UIUC_NPZ}"))
        train, _, _, xg_r, rows = mc.load(scheme, rows=True, paths=paths)
        out[nc] = (train, rows, xg_r)
    return out


def ft_cases(kept, xg, arcs, where):
    """--finetune: the training material from the ASPIRE cases of the MAIN group, as padded arrays (one row per case):
    W (taps x 100) reads a 100-point curve at the case's REAL taps along the surface (curve_at, written as a matrix, so
    training uses the same reading as the scoring); meas = the measured Cp; wt = each tap's chord share (cell_weights per
    surface, the case's weights sum to 1); read/mask = FT_LAYOUTS given-tap layouts drawn once (counts 1..33 that the
    case's usable taps allow, both surfaces as surface_layout; values at the nearest stored point, as the scoring);
    af/alpha/lre = airfoil index, given angle, log10 Re; airfoil = the UIUC name. -> SimpleNamespace of numpy arrays."""
    main = [c for c in kept if c["group"] == "main"]
    rng = np.random.default_rng([SEED, 95])
    n_t = max(len(c["x_up"]) + len(c["x_lo"]) for c in main)
    nc_, eye = len(main), np.eye(2 * NX)
    A = SimpleNamespace(W=np.zeros((nc_, n_t, 2 * NX), np.float32), meas=np.zeros((nc_, n_t), np.float32),
                        wt=np.zeros((nc_, n_t), np.float32), read=np.zeros((nc_, FT_LAYOUTS, 2 * NX), np.float32),
                        mask=np.zeros((nc_, FT_LAYOUTS, len(CAND)), dtype=bool), af=np.zeros(nc_, np.int64),
                        alpha=np.zeros(nc_, np.float32), lre=np.zeros(nc_, np.float32),
                        airfoil=np.array([c["uiuc"] for c in main]), case=np.array([c["case"] for c in main]))
    for i, c in enumerate(main):
        nu, nl = len(c["x_up"]), len(c["x_lo"])
        arc = arcs[c["uiuc"]]
        A.W[i, :nu + nl] = np.array([np.r_[curve_at(eye[g], xg, c["x_up"], c["x_lo"], arc)] for g in range(2 * NX)]).T
        meas = np.r_[c["cp_up"], c["cp_lo"]]
        A.meas[i, :nu + nl] = meas
        w = np.r_[cell_weights(c["x_up"]), cell_weights(c["x_lo"])]
        A.wt[i, :nu + nl] = w / w.sum()
        ju, _, uu = aspire_snap(c["x_up"], True, xg)
        jl, _, ul = aspire_snap(c["x_lo"], False, xg)
        j, use_up, use_lo = np.r_[ju, jl], np.flatnonzero(uu), nu + np.flatnonzero(ul)
        ks = [k for k in TAP_COUNTS if k <= len(use_up) + len(use_lo)]
        for p_ in range(FT_LAYOUTS):
            sel = surface_layout(rng, use_up, use_lo, ks[rng.integers(len(ks))])
            A.read[i, p_, j[sel]] = meas[sel]
            A.mask[i, p_, np.searchsorted(CAND, j[sel])] = True
        A.af[i], A.alpha[i], A.lre[i] = where[c["uiuc"]], c["alpha"], np.log10(c["re"])
    return A


def ft_member(torch, dev, net0, seed, inputs, out_scale, At, groups, xloss_of, x_rows, steps, use_re):
    """One network fine-tuned: a COPY of net0 (net0 is not changed), FT_STEPS steps of AdamW at FT_LR, each step the
    ASPIRE error of FT_BATCH_ASPIRE samples (airfoil drawn first: every airfoil in groups equally often) plus FT_W_XFOIL x
    the XFOIL error of FT_BATCH_XFOIL rows of x_rows (ml_cohort.net_loss_fn). Fixed random draws (seed)."""
    net = copy.deepcopy(net0).train()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=FT_LR, weight_decay=mc.MLP_WEIGHT_DECAY)
    xloss = xloss_of(net)
    for _ in range(steps):
        g = rng.integers(0, len(groups), FT_BATCH_ASPIRE)
        ci = torch.as_tensor(np.array([groups[k][rng.integers(len(groups[k]))] for k in g]), device=dev)
        li = torch.as_tensor(rng.integers(0, FT_LAYOUTS, FT_BATCH_ASPIRE), device=dev)
        x, base, _ = inputs(At.read[ci, li], At.mask[ci, li], At.af[ci], At.alpha[ci], At.lre[ci] if use_re else None)
        pred = base + out_scale * net(x)
        at = torch.einsum("btg,bg->bt", At.W[ci], pred)
        loss = (At.wt[ci] * ((at - At.meas[ci]) / out_scale) ** 2).sum(dim=1).mean()
        rows = x_rows[torch.randint(0, len(x_rows), (FT_BATCH_XFOIL,), device=x_rows.device)]
        loss = loss + FT_W_XFOIL * xloss(rows)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def ft_run(torch, dev, nets, st, inputs, A, x_rows, xloss_of, job_af, readings, masks, af, alpha, lre, fit, steps):
    """Leave one airfoil out: for each airfoil with scored layouts, the networks fine-tuned on the OTHER main-group
    airfoils predict that airfoil's layouts; then the networks fine-tuned on ALL main-group airfoils (also used for
    airfoils with no main-group case, which they never saw). -> (out-of-fold curves, their spread, final networks)."""
    use_re = st["re_ms"] is not None
    T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    At = SimpleNamespace(W=T(A.W), meas=T(A.meas), wt=T(A.wt), read=T(A.read), mask=T(A.mask, torch.bool),
                         af=T(A.af, torch.long), alpha=T(A.alpha), lre=T(A.lre))
    main_afs = sorted(set(A.airfoil))
    t0 = time.time()

    def train_on(afs, label):
        groups = [np.flatnonzero(A.airfoil == a_) for a_ in afs]
        out = []
        for j, n0 in enumerate(nets):
            out.append(ft_member(torch, dev, n0, 1000 * SEED + 500 + j, inputs, st["out_scale"], At, groups,
                                 lambda n_, nc=st["ncrit"][j]: xloss_of(n_, nc), x_rows[st["ncrit"][j]], steps, use_re))
            print(f"\r[finetune] {label}: network {j + 1}/{len(nets)} done, {time.time() - t0:.0f} s so far" + " " * 10,
                  end="", flush=True)
        print()
        return out
    final = train_on(main_afs, f"all {len(main_afs)} main-group airfoils ({', '.join(main_afs)})")
    pred = np.empty((len(readings), 2 * NX), dtype=np.float32)
    spread = np.empty(len(readings))
    for n in sorted(set(job_af)):
        fold = [a_ for a_ in main_afs if a_ != n]
        fnets = final if n not in main_afs else train_on(fold, f"left out {n} (trained on {len(fold)} airfoils)")
        r_ = np.flatnonzero(job_af == n)
        p_, s_, f_ = net_predict(torch, dev, fnets, inputs, st["out_scale"], readings[r_], masks[r_], af[r_], alpha[r_],
                                 lre=lre[r_] if use_re else None)
        if not np.allclose(f_, fit[r_]):
            raise SystemExit("internal check failed: the fitted angle changed with the networks (it must not)")
        pred[r_], spread[r_] = p_, s_
    return pred, spread, final


def run_aspire_test(scheme="logical", limits=(CHORD_MM, TAP_SPACING_MM, MIN_THICKNESS_MM), version=NET_VERSION, finetune=None):
    """The networks of version on ASPIRE (see the module text). finetune: None, or {'steps', 'replay', 'save_anyway'}
    for --finetune (leave-one-airfoil-out fine-tuning; the outputs are those of version + 'ft')."""
    t0 = time.time()
    lim = "" if limits[1] > 0 or limits[2] > 0 else "_nolimits"
    if finetune is None and version.endswith("ft"):
        raise SystemExit(f"the {version} networks were fine-tuned ON these ASPIRE data, so scoring them here would be "
                         f"in-sample. Their honest ASPIRE result is the leave-one-airfoil-out run that made them (py "
                         f"aspire_test.py --finetune --net {mc.NET_DERIVED.get(version, version[:-2])}), saved in "
                         f"aspire_test_{scheme}{lim}{NET_FILES[version]}.csv; --coverage, --paper-figs and --tunnel read it.")
    out_version = version if finetune is None else version + "ft"
    if out_version not in NET_FILES or (finetune is not None and (version.endswith("ft") or version == "v1")):
        raise SystemExit(f"--finetune starts from v2 or v2nc, not {version}")
    tag = scheme + lim + NET_FILES[out_version]
    ppath = PLACE_DIR / f"placement_net_{scheme}{lim}{NET_FILES[version]}.pt"
    for f_ in (ASPIRE_CSV, ppath, md.UIUC_NPZ, md.SPLITS_CSV):
        if not f_.exists():
            raise SystemExit(f"{f_} not found." + ("  Run  py aspire_to_csv.py  first." if f_ == ASPIRE_CSV else
                                                   "  Run  py ml_cohort.py --placement-net  first." if f_ == ppath else ""))
    if finetune is None:
        print(f"=== saved networks ({version}) on REAL measured Cp (ASPIRE): scored on WITHHELD taps; trains nothing, changes "
              "no file of the training run ===")
    else:
        print(f"=== FINE-TUNING the saved {version} networks on REAL measured Cp (ASPIRE), scored LEAVING ONE AIRFOIL OUT on "
              f"withheld taps -> version {out_version}; {finetune['steps']} steps per network, step size {FT_LR:g}, "
              f"{FT_BATCH_ASPIRE} ASPIRE samples + {FT_BATCH_XFOIL} XFOIL rows per step; changes no existing file ===")
    for f_ in (ASPIRE_CSV, ppath, md.UIUC_NPZ):
        print(f"  reads {f_} (saved {time.strftime('%Y-%m-%d %H:%M', time.localtime(f_.stat().st_mtime))})")
    # ---- cases, with every left-out case counted by its reason
    cases, bad_rows = aspire_cases(ASPIRE_CSV)
    print(f"[aspire] {len(cases) + len(bad_rows)} cases in the file; {len(bad_rows)} fail the format checks")
    if len(bad_rows):
        print(bad_rows.groupby(["airfoil", "reason"]).size().rename("cases").to_string())
    sp = pd.read_csv(md.SPLITS_CSV, usecols=["airfoil", f"split_{scheme}"])
    split_of = dict(zip(sp.airfoil, sp[f"split_{scheme}"]))
    left, kept = [], []
    for c in cases:
        u = ASPIRE_MAP.get(c["airfoil"])
        lo, hi = ASPIRE_RE_SIDE
        if not lo <= c["re"] <= hi:
            left.append((c["airfoil"], f"Re outside {lo:.0e} to {hi:.0e}"))
        elif c["mach"] > ASPIRE_MACH_MAX:
            left.append((c["airfoil"], f"Mach above {ASPIRE_MACH_MAX}"))
        elif u is None:
            left.append((c["airfoil"], "no UIUC shape file named in ASPIRE_MAP"))
        elif u not in split_of:
            left.append((c["airfoil"], f"{u} not in {md.SPLITS_CSV}"))
        else:
            main = (ASPIRE_RE_MAIN[0] <= c["re"] <= ASPIRE_RE_MAIN[1]) and (ASPIRE_ALPHA[0] <= c["alpha"] <= ASPIRE_ALPHA[1])
            kept.append({**c, "uiuc": u, "split": split_of[u], "group": "main" if main else "outside"})
    if left:
        lt = pd.DataFrame(left, columns=["airfoil", "reason"])
        print(f"[aspire] {len(lt)} cases left out:")
        for why, h in lt.groupby("reason"):
            n_ = h.airfoil.value_counts()
            print(f"  {why}: {len(h)} cases of {len(n_)} airfoils" + (" (all are listed in the file's summary; "
                  "py aspire_to_csv.py prints it)" if why.startswith("Re outside") else
                  ": " + ", ".join(f"{k} ({v})" for k, v in n_.items())))
    if not kept:
        raise SystemExit("no ASPIRE case is usable")
    # ---- shapes, panel solutions, XFOIL curves, saved networks (and, for --finetune, the XFOIL rows kept in training)
    z = np.load(md.UIUC_NPZ)
    xg = z["xg"].astype(np.float64)
    torch, dev = load_torch()
    nets, st = load_nets(torch, dev, ppath)
    replay = ft_replay(scheme, st, finetune.get("replay")) if finetune is not None else {}
    for nc, (_, _, xg_r) in replay.items():
        if not np.allclose(xg_r, xg):
            raise SystemExit(f"the Ncrit {nc:g} XFOIL file uses another x grid than {md.UIUC_NPZ}")
    anames = sorted({c["uiuc"] for c in kept})                     # the ASPIRE airfoils
    names = sorted(set(anames).union(*(set(r_.airfoil) for _, r_, _ in replay.values())))
    v0, v90, bad = panel_table(names, xg)
    where = {n: i for i, n in enumerate(names)}
    arcs = {n: arc_maps(*read_contour(shape_path(n, "uiuc"))) for n in anames}
    z_af, z_re, z_al, z_cp = z["airfoil"], z["re"].astype(np.float64), z["alpha"].astype(np.float64), z["cp"]
    out_scale, calib = st["out_scale"], st["calib"]
    inputs = net_parts(torch, dev, v0, v90, bad, st["mu"], out_scale, st["alpha_ms"], st["re_ms"], st["fit_range"])
    print(f"[aspire] {len(nets)} networks loaded (version {st['version']}: Re input {'yes' if st['re_ms'] else 'no'}, angle fit "
          f"+-{st['fit_range']:g} deg); error-band factor from XFOIL validation {calib:.2f} x spread")
    # ---- per airfoil: what is used, and how noisy its taps are
    for c in kept:
        su, nu_ = tap_scatter(c["x_up"], c["cp_up"])
        sl, nl_ = tap_scatter(c["x_lo"], c["cp_lo"])
        c["scatter"] = float(np.sqrt(np.nanmean([su ** 2, sl ** 2]))) if nu_ + nl_ else np.nan
    kt = pd.DataFrame([{k: c[k] for k in ("airfoil", "source", "uiuc", "split", "group", "re", "alpha", "mach", "scatter")} |
                       {"taps": len(c["x_up"]) + len(c["x_lo"]), "merged": c["merged"]} for c in kept])
    summ = kt.groupby(["uiuc", "split", "group"]).agg(
        aspire=("airfoil", "first"), cases=("re", "size"),
        re=("re", lambda s: ", ".join(f"{v:.0f}" for v in sorted(s.unique()))), alpha=("alpha", lambda s: f"{s.min():g}..{s.max():g}"),
        mach_max=("mach", "max"), taps=("taps", "median"), scatter=("scatter", "median"))
    print("\n=== cases used, per airfoil (split = its label in ml_splits.csv: uiuc_train = trained on as XFOIL data) ===\n"
          f" scatter = median tap noise estimate in Cp (x/c >= {ASPIRE_SCATTER_X:g}; an UPPER estimate, curvature counts too); "
          "training used 0.02\n" + summ.round(3).to_string())
    amb_t = pd.DataFrame([{"airfoil": c["uiuc"], "group": c["group"], "ambiguous": c["ambiguous"]} for c in kept])
    amb_t = amb_t.groupby(["airfoil", "group"]).agg(cases=("ambiguous", "size"), cases_with=("ambiguous", lambda v: int((v > 0).sum())),
                                                    points_left_out=("ambiguous", "sum"))
    print(f"\n[aspire] SURFACE-AMBIGUOUS nose points left out of input and scoring (upper points at x/c {ASPIRE_AMB_X[0]:g}-"
          f"{ASPIRE_AMB_X[1]:g} with Cp > {ASPIRE_AMB_CP:g} at alpha >= {ASPIRE_AMB_ALPHA:g} deg, the mirror for lower points, and "
          "leading-edge points listed on both surfaces). NOTE: the stagnation zone is still under-resolved by the 50-point "
          "training grid; leaving these points out does not fix that\n" + amb_t[amb_t.points_left_out > 0].to_string())
    if bad[[where[n] for n in anames]].any():
        print(f"[aspire] panel method unreliable for: {', '.join(n for n in anames if bad[where[n]])} "
              "(the network uses the mean training curve as its start there)")
    # ---- layouts: random 8 and 16 taps (both surfaces used), and 'half' (every second usable tap of each surface)
    rng = np.random.default_rng([SEED, 90])
    jobs, snaps = [], []
    for ci, c in enumerate(kept):
        ju, du, uu = aspire_snap(c["x_up"], True, xg)
        jl, dl, ul = aspire_snap(c["x_lo"], False, xg)
        nu = len(ju)
        j, dist, use = np.r_[ju, jl], np.r_[du, dl], np.r_[uu, ul]
        snaps.append(dist[use])
        use_up, use_lo = np.flatnonzero(uu), nu + np.flatnonzero(ul)
        lays = []
        for k in TAP_COUNTS:
            for d_ in range(ASPIRE_DRAWS if k in ASPIRE_KS else ASPIRE_SWEEP_DRAWS):
                sel = surface_layout(rng, use_up, use_lo, k)
                if sel is not None and len(j) - k >= ASPIRE_MIN_HELD:
                    lays.append((f"random{k}", d_, sel))
        half = np.sort(np.r_[use_up[::2], use_lo[::2]])[:max(TAP_COUNTS)]
        if len(j) - len(half) >= ASPIRE_MIN_HELD:
            lays.append(("half", 0, half))
        jobs += [(ci, name, d_, sel, j) for name, d_, sel in lays]
    snaps = np.concatenate(snaps)
    print(f"\n[aspire] taps moved to the nearest stored point (network inputs only; withheld taps are scored at their own x): "
          f"median {np.median(snaps):.4f}, 95% {np.quantile(snaps, 0.95):.4f}, largest {snaps.max():.4f} chords")
    if not jobs:
        raise SystemExit("no layout leaves enough withheld taps")
    readings = np.zeros((len(jobs), 2 * NX), dtype=np.float32)
    masks = np.zeros((len(jobs), len(CAND)), dtype=bool)
    af = np.zeros(len(jobs), dtype=np.int64)
    alpha = np.zeros(len(jobs), dtype=np.float32)
    lre = np.zeros(len(jobs), dtype=np.float32)
    for r, (ci, _, _, sel, j) in enumerate(jobs):
        c = kept[ci]
        readings[r, j[sel]] = np.r_[c["cp_up"], c["cp_lo"]][sel]
        masks[r, np.searchsorted(CAND, j[sel])] = True
        af[r], alpha[r], lre[r] = where[c["uiuc"]], c["alpha"], np.log10(c["re"])
    pred, spread, fit, start = net_predict(torch, dev, nets, inputs, out_scale, readings, masks, af, alpha, return_base=True,
                                           lre=lre)
    pred_base = None
    if finetune is not None:
        use_re = st["re_ms"] is not None
        A = ft_cases(kept, xg, arcs, where)
        print(f"\n[finetune] training material: {len(A.case)} main-group cases of {len(set(A.airfoil))} airfoils "
              f"({', '.join(f'{n} {int((A.airfoil == n).sum())}' for n in sorted(set(A.airfoil)))} cases; every airfoil drawn "
              f"equally often), {FT_LAYOUTS} given-tap layouts each; error at ALL real taps, chord-weighted")
        w_chord = mc.chord_weights(xg)
        w_eq = float(st["meta"].get("w_equal", mc.NET_W_EQUAL))
        w_train = (1 - w_eq) * w_chord / w_chord.mean() + w_eq
        own0 = np.zeros((1, len(TAP_COUNTS), len(CAND)), dtype=bool)          # no Task A layouts here: random ones only
        x_rows, rules_of = {}, {}
        for nc, (cv, rw, _) in replay.items():
            cols = [cv, rw.airfoil.map(where).to_numpy(np.float32)[:, None], rw.alpha.to_numpy(np.float32)[:, None],
                    np.full((len(rw), 1), -1.0, np.float32)] + ([np.log10(rw.re.to_numpy(np.float64)).astype(np.float32)[:, None]]
                                                                if use_re else [])
            x_rows[nc] = torch.from_numpy(np.concatenate(cols, axis=1)).to(dev)
            rules_of[nc] = mc.net_rules(cv)
            print(f"[finetune] Ncrit {nc:g}: {len(rw)} XFOIL rows of {rw.airfoil.nunique()} airfoils kept in training (random "
                  f"layouts, tap noise {float(st['meta'].get('noise', mc.NET_NOISE)):g}, angle error "
                  f"{float(st['meta'].get('alpha_err', mc.NET_ALPHA_ERR)):g} deg, the three physics rules)")
        del replay
        xloss_of = lambda n_, nc: mc.net_loss_fn(torch, dev, n_, inputs, own0, out_scale, w_train, rules_of[nc],
                                                 float(st["meta"].get("noise", mc.NET_NOISE)),
                                                 float(st["meta"].get("alpha_err", mc.NET_ALPHA_ERR)), 0.0, use_re)[0]
        job_af = np.array([kept[ci]["uiuc"] for ci, _, _, _, _ in jobs])
        pred_base = pred
        pred, spread, final_nets = ft_run(torch, dev, nets, st, inputs, A, x_rows, xloss_of, job_af, readings, masks, af,
                                          alpha, lre, fit, finetune["steps"])
        del x_rows
    # ---- scores at the withheld taps (plain and chord-weighted, per chord region) and CN from the taps
    xf_cache, xf_tab, rows = {}, {}, []
    for r, (ci, lay, d_, sel, j) in enumerate(jobs):
        c = kept[ci]
        nu = len(c["x_up"])
        xs, meas = np.r_[c["x_up"], c["x_lo"]], np.r_[c["cp_up"], c["cp_lo"]]
        is_up = np.arange(len(xs)) < nu
        held = np.setdiff1d(np.arange(len(xs)), sel)
        w = np.zeros(len(xs))                                       # chord share of each WITHHELD tap, per surface
        for surf in (is_up, ~is_up):
            h_ = held[surf[held]]
            w[h_] = cell_weights(xs[h_])
        reg = np.digitize(xs, ASPIRE_REGIONS) - 1
        if ci not in xf_cache:
            xf_cache[ci] = aspire_xfoil(z_af, z_re, z_al, z_cp, c["uiuc"], c["re"], c["alpha"])
        xf, re_used = xf_cache[ci]
        key = (c["uiuc"], re_used)
        if key not in xf_tab:
            rows_ = np.flatnonzero((z_af == c["uiuc"]) & (z_re == re_used))
            rows_ = rows_[np.argsort(z_al[rows_])]
            xf_tab[key] = (z_al[rows_], z_cp[rows_].astype(np.float64))
        gu, gl = sel[is_up[sel]], sel[~is_up[sel]]
        arc = arcs[c["uiuc"]]
        xff, a_xff = xfoil_fit(*xf_tab[key], xg, xs[gu], meas[gu], xs[gl], meas[gl], c["alpha"], arc=arc)
        rec = dict(case=c["case"], aspire=c["airfoil"], source=c["source"], airfoil=c["uiuc"], split=c["split"], group=c["group"],
                   re=c["re"], mach=c["mach"], alpha=c["alpha"], layout=lay, draw=d_, taps_given=len(sel), taps_held=len(held),
                   given_upper=len(gu), fit_alpha=float(fit[r]), xfoil_fit_alpha=a_xff, spread=float(spread[r]),
                   xfoil_re=re_used, scatter=c["scatter"], cn_meas=taps_cn(c["x_up"], c["cp_up"], c["x_lo"], c["cp_lo"]),
                   given=";".join(f"{'u' if i < nu else 'l'}{xs[i]:.4f}" for i in sel))
        for m, curve in (("xfoil", xf), ("xfoilfit", xff), ("start", start[r]), ("net", pred[r])) + \
                (() if pred_base is None else (("netbase", pred_base[r]),)):
            if curve is None:
                for col in ("rmse", "rmsew", "cn", "sse_up", "sse_lo", "sse_nosex") + tuple(f"sse{g}" for g in range(len(ASPIRE_REGION_NAMES))):
                    rec[f"{col}_{m}"] = np.nan
                continue
            pu, pl = curve_at(np.asarray(curve, np.float64), xg, c["x_up"], c["x_lo"], arc)
            e2 = (np.r_[pu, pl] - meas) ** 2
            hu, hl = held[is_up[held]], held[~is_up[held]]
            rec[f"sse_up_{m}"], rec[f"sse_lo_{m}"] = float(e2[hu].sum()), float(e2[hl].sum())
            xu_, xl_ = curve_at(np.asarray(curve, np.float64), xg, c["x_up"], c["x_lo"])        # read in x, for comparison
            nose = held[xs[held] < ASPIRE_REGIONS[2]]
            rec[f"sse_nosex_{m}"] = float(((np.r_[xu_, xl_] - meas) ** 2)[nose].sum())
            rec[f"rmse_{m}"] = float(np.sqrt(e2[held].mean()))
            rec[f"rmsew_{m}"] = float(np.sqrt((w[held] * e2[held]).sum() / w[held].sum()))
            rec[f"cn_{m}"] = taps_cn(c["x_up"], pu, c["x_lo"], pl)
            for g in range(len(ASPIRE_REGION_NAMES)):
                rec[f"sse{g}_{m}"] = float(e2[held][reg[held] == g].sum())
        for g in range(len(ASPIRE_REGION_NAMES)):
            rec[f"n{g}"] = int((reg[held] == g).sum())
        rec["n_up"], rec["n_lo"] = int(is_up[held].sum()), int((~is_up[held]).sum())
        rec["n_nose"] = int((xs[held] < ASPIRE_REGIONS[2]).sum())
        rec["upper_sucks"] = upper_sucks_share(c["x_up"], c["cp_up"], c["x_lo"], c["cp_lo"]) if c["alpha"] >= ASPIRE_CHECK_ALPHA else np.nan
        rows.append(rec)
    res = pd.DataFrame(rows)
    res["band_xfoil"] = calib * res.spread
    res["covered_xfoil"] = res.rmsew_net <= res.band_xfoil
    no_xf = res.drop_duplicates("case").rmse_xfoil.isna()
    if no_xf.any():
        print(f"[aspire] no XFOIL curve at the given angle for {int(no_xf.sum())} cases (XFOIL did not converge there, or the "
              "angle is beyond the stall cut); their 'XFOIL, given angle' columns are empty, the others are still scored")
    # ---- tables
    rms = lambda s: float(np.sqrt(np.nanmean(np.square(s)))) if pd.Series(s).notna().any() else np.nan
    labels = dict(METHODS)

    def table(d, by, col="rmsew"):
        g = d.groupby(by, observed=True)
        t = pd.DataFrame({"cases": g.case.nunique()})
        for m, lab in METHODS:
            t[lab] = g[f"{col}_{m}"].apply(rms)
        for m in ("xfoil", "xfoilfit"):
            win = (d[f"{col}_net"] < d[f"{col}_{m}"]).astype(float).where(d[f"{col}_{m}"].notna())
            t[f"net better than {labels[m]}"] = win.groupby([d[b] for b in np.atleast_1d(by)], observed=True).mean()
        return t.round(4)

    def ci_text(d, m, col="rmsew"):
        lo_, hi_ = boot_ci(d.case.to_numpy(), d[f"{col}_{m}"].to_numpy() ** 2)
        return f"{rms(d[f'{col}_{m}']):.4f} [{lo_:.4f}, {hi_:.4f}]"
    common = res[[f"rmsew_{m}" for m, _ in METHODS]].notna().all(axis=1)
    for grp in ("main", "outside"):
        d = res[(res.group == grp) & common & res.layout.isin(MAIN_LAYOUTS)]
        gone = res[(res.group == grp) & ~common & res.layout.isin(MAIN_LAYOUTS)]
        if d.empty:
            continue
        head = ("MAIN: Re 1e5 to 5e5, angles -5 to 30 deg" if grp == "main" else
                "OUTSIDE the training range (Re 5e4 to 1e5 or 5e5 to 6e5, or angles beyond -5..30 deg): for information")
        print(f"\n{'=' * 118}\n=== {head}\n{'=' * 118}")
        if len(gone):
            print(f"[compare] every table below uses the SAME layouts for all four curves: {gone.case.nunique()} cases "
                  f"({len(gone)} layouts) are left out because an XFOIL curve was missing (angle beyond the stored XFOIL "
                  f"data): {', '.join(f'{k} ({v})' for k, v in gone.drop_duplicates('case').airfoil.value_counts().items())}")
        print("Cp error at the WITHHELD taps, CHORD-WEIGHTED (each withheld tap counts for the stretch of chord it covers, as "
              "the chord-fair error of ml_cohort.py); RMS over cases. 'XFOIL, fitted angle' = the XFOIL curve whose angle "
              "best matches the SAME given taps (what a classic twin does)")
        print("--- per layout\n" + table(d, "layout").to_string())
        tp = table(d, "layout", "rmse")
        print("--- per layout, PLAIN (every withheld tap counts equally; the measure of the first run)\n" +
              tp[[c_ for c_ in tp.columns if not c_.startswith("net better")]].to_string())
        e = d[d.layout == "random16"]
        print("--- 95% confidence intervals (bootstrap over whole cases), 16 random taps, chord-weighted:")
        for m, lab in METHODS:
            print(f"    {lab:22s} {ci_text(e, m)}")
        for m in ("xfoil", "xfoilfit"):
            lo_, hi_ = boot_diff_ci(e.case.to_numpy(), e.rmsew_net.to_numpy() ** 2, e[f"rmsew_{m}"].to_numpy() ** 2)
            print(f"    network minus {labels[m]:20s} {rms(e.rmsew_net) - rms(e[f'rmsew_{m}']):+.4f} [{lo_:+.4f}, {hi_:+.4f}]"
                  f"  ({'network better: the whole interval is below 0' if hi_ < 0 else 'worse: the whole interval is above 0' if lo_ > 0 else 'not a clear difference: the interval contains 0'})")
        print("--- per airfoil, 16 random taps, chord-weighted\n" + table(e, ["airfoil", "split"]).to_string())
        print("--- per angle band, 16 random taps, chord-weighted\n" +
              table(e.assign(band=pd.cut(e.alpha, ALPHA_EDGES, labels=ALPHA_BANDS, right=False)), "band").to_string())
        rt = pd.DataFrame(index=[f"{n_} ({int(e[f'n{g}'].sum())} taps)" for g, n_ in enumerate(ASPIRE_REGION_NAMES)])
        for m, lab in METHODS:
            rt[lab] = [np.sqrt(e[f"sse{g}_{m}"].sum() / e[f"n{g}"][e[f"sse{g}_{m}"].notna()].sum())
                       if e[f"n{g}"].sum() else np.nan for g in range(len(ASPIRE_REGION_NAMES))]
        print("--- per chord region, 16 random taps: plain Cp RMSE of all withheld taps in the region (pooled); every curve is "
              "read at the taps along the SURFACE (arc length)\n" + rt.round(4).to_string())
        nx_ = e.n_nose.sum()
        print(f"    for comparison, the first {ASPIRE_REGIONS[2]:.0%} of chord read in x (as in the earlier runs): " + ", ".join(
            f"{lab} {np.sqrt(e[f'sse_nosex_{m}'].sum() / nx_):.4f}" for m, lab in METHODS) + f"  ({int(nx_)} taps)")
        cn = pd.DataFrame({lab: [rms(e[f"cn_{m}"] - e.cn_meas)] for m, lab in METHODS}, index=["CN error (RMS)"])
        print("--- normal force CN from the taps (each curve read at the real tap positions, integrated the same way), "
              "16 random taps\n" + cn.round(4).to_string())
        ang = pd.DataFrame({"cases": e.groupby("airfoil").case.nunique(),
                            "XFOIL fit minus given": (e.xfoil_fit_alpha - e.alpha).groupby(e.airfoil).mean(),
                            "network fit minus given": (e.fit_alpha - e.alpha).groupby(e.airfoil).mean()})
        print("--- angle offsets, 16 random taps (deg, mean): 'xfoil fit' = the angle of the best-matching XFOIL curve, i.e. "
              "the EFFECTIVE angle by XFOIL's physics;\n    'network fit' = the network's IDEAL-flow fit, which sits "
              "about 1.9 deg below the true angle even on XFOIL data (that is expected)\n" + ang.round(2).to_string())
        print(f"--- error band from XFOIL validation ({calib:.2f} x spread) holds in {e.covered_xfoil.mean():.0%} of the 16-tap "
              f"layouts here ({ASPIRE_COVER:.0%} intended)")
    # ---- data checks per airfoil (all groups): is the data itself plausible?
    one = res[(res.layout == "random16") & (res.draw == 0)]
    e16 = res[res.layout == "random16"]
    chk = []
    for n, g in one.groupby("airfoil"):
        rec = {"airfoil": n, "cases": g.case.nunique(), "upper sucks (alpha>=4)": g.upper_sucks.mean()}
        sl_m, sl_x = [], []
        for _, h in g[(g.alpha >= ASPIRE_SLOPE_ALPHA[0]) & (g.alpha <= ASPIRE_SLOPE_ALPHA[1])].groupby("re"):
            h = h[h.cn_xfoil.notna()]
            if h.alpha.nunique() >= 3:
                sl_m.append(np.polyfit(h.alpha, h.cn_meas, 1)[0])
                sl_x.append(np.polyfit(h.alpha, h.cn_xfoil, 1)[0])
        rec["CN slope /deg, measured"] = float(np.median(sl_m)) if sl_m else np.nan
        rec["CN slope /deg, XFOIL"] = float(np.median(sl_x)) if sl_x else np.nan
        h = e16[e16.airfoil == n]
        for m, lab in (("xfoilfit", "XFOIL fit"), ("net", "network")):
            for sf in ("up", "lo"):
                ok = h[f"sse_{sf}_{m}"].notna()
                rec[f"{lab} err {'upper' if sf == 'up' else 'lower'}"] = (
                    float(np.sqrt(h[f"sse_{sf}_{m}"][ok].sum() / h[f"n_{sf}"][ok].sum())) if h[f"n_{sf}"][ok].sum() else np.nan)
        flags = []
        if rec["upper sucks (alpha>=4)"] < 0.8:
            flags.append("upper surface does not suck more than the lower at positive angles")
        ratio = rec["CN slope /deg, measured"] / rec["CN slope /deg, XFOIL"] if rec["CN slope /deg, XFOIL"] else np.nan
        if np.isfinite(ratio) and not 0.6 <= ratio <= 1.4:
            flags.append(f"lift slope {ratio:.2f} x XFOIL's")
        eu, el_ = rec["XFOIL fit err upper"], rec["XFOIL fit err lower"]
        if np.isfinite(eu) and np.isfinite(el_) and max(eu, el_) > 2 * min(eu, el_):
            flags.append(f"error mostly on the {'upper' if eu > el_ else 'lower'} surface")
        rec["flags"] = "; ".join(flags) if flags else "-"
        chk.append(rec)
    chk = pd.DataFrame(chk).set_index("airfoil")
    chk["slope ratio"] = chk["CN slope /deg, measured"] / chk["CN slope /deg, XFOIL"]
    main_af = set(res[res.group == "main"].airfoil)
    suspect = []
    for n in chk.index:
        oth = chk.loc[[o for o in chk.index if o != n and o in main_af]]
        if n in main_af and len(oth) and chk.loc[n, "slope ratio"] < ASPIRE_SUSPECT_SLOPE and all(
                chk.loc[n, f"XFOIL fit err {sf}"] > ASPIRE_SUSPECT_ERR * oth[f"XFOIL fit err {sf}"].median()
                for sf in ("upper", "lower")):
            suspect.append(n)
            chk.loc[n, "flags"] = ("SUSPECT DATA (left out of the error-band fit); " +
                                   ("" if chk.loc[n, "flags"] == "-" else chk.loc[n, "flags"]))
    print("\n=== DATA CHECKS per airfoil (all cases; is the measured data itself plausible?) ===\n"
          f" upper sucks = share of upper taps (x/c 0.05-0.9) with Cp below the lower surface's at the same x, cases at "
          f"{ASPIRE_CHECK_ALPHA:g} deg and above (near 1 expected)\n"
          f" CN slope = lift-curve slope of CN from the taps, per degree, angles {ASPIRE_SLOPE_ALPHA[0]:g} to "
          f"{ASPIRE_SLOPE_ALPHA[1]:g} deg (median over Re); XFOIL read at the same taps. Thin-airfoil theory gives about 0.11\n"
          " err upper/lower = plain Cp RMSE of the withheld taps on each surface, 16 random taps\n"
          " flags: upper sucks below 0.8, slope outside 0.6-1.4 x XFOIL's, or one surface's error more than twice the other's\n"
          f" SUSPECT DATA (main group only): slope ratio below {ASPIRE_SUSPECT_SLOPE:g} AND the XFOIL-fit error on BOTH surfaces "
          f"above {ASPIRE_SUSPECT_ERR:g} x the median of the other airfoils' (the data do not behave like a 2-D airfoil of "
          "that shape: likely a different model, tap positions or 3-D flow)\n" + chk.round(3).to_string())
    if suspect:
        print(f"[aspire] SUSPECT data: {', '.join(suspect)}. Left out of the error-band fit only (both bands are printed below); "
              "kept in every other table. Check the source report of these measurements.")
    # ---- real-data "how many taps": the network on every count, random layouts (main group, all four curves present)
    sw = res[(res.group == "main") & common & res.layout.str.startswith("random")].copy()
    sw["k"] = sw.taps_given
    sweep_save = {}
    if not sw.empty:
        g = sw.groupby("k")
        tab = pd.DataFrame({"cases": g.case.nunique(), "layouts": g.size(),
                            "network": g.rmsew_net.apply(rms), "XFOIL, fitted angle": g.rmsew_xfoilfit.apply(rms),
                            "XFOIL, given angle": g.rmsew_xfoil.apply(rms)})
        for t in ASPIRE_TARGETS:
            tab[f"share <= {t:g}"] = g.rmsew_net.apply(lambda v, t=t: float((v <= t).mean()))
        print("\n=== REAL-DATA TAP COUNT (main group): chord-weighted Cp error at the withheld taps per number of GIVEN taps, "
              "RANDOM layouts (both surfaces used), RMS over cases; share = layouts whose network error meets the target ===\n"
              " Random layouts are not chosen by Task A: with Task A's layouts fewer taps are needed, so these counts are an "
              "UPPER bound for real air.\n A count is only scored on cases with at least that many taps + "
              f"{ASPIRE_MIN_HELD} to withhold, so where 'cases' drops (airfoils with few taps leave), rows are not like for like\n"
              + tab.round(4).to_string())
        ks_ = tab.index.to_numpy()
        for t in ASPIRE_TARGETS:
            ok_rms = ks_[tab.network.to_numpy() <= t]
            ok_90 = ks_[tab[f"share <= {t:g}"].to_numpy() >= 0.9]
            print(f"  Cp chord <= {t:g} on real air: RMS over cases met from {ok_rms.min() if len(ok_rms) else 'none of the'} taps; "
                  f"90% of layouts meet it from {ok_90.min() if len(ok_90) else 'none of the'} taps (random layouts)")
        sweep_save = {"sweep_taps": ks_, "sweep_net": tab.network.to_numpy(), "sweep_xfoilfit": tab["XFOIL, fitted angle"].to_numpy(),
                      "sweep_targets": np.array(ASPIRE_TARGETS),
                      "sweep_share": np.array([tab[f"share <= {t:g}"].to_numpy() for t in ASPIRE_TARGETS])}
    # ---- error band recalibrated on REAL data, checked by leaving one airfoil out at a time (main group)
    d_all = res[(res.group == "main") & res.rmsew_net.notna() & res.layout.isin(MAIN_LAYOUTS)]
    eq_w = lambda t: 1.0 / t.airfoil.map(t.airfoil.value_counts()).to_numpy()      # every airfoil counts equally
    forms = ("scale", "floor")
    if suspect:
        for f_ in forms:
            p_ = band_fit(d_all.rmsew_net.to_numpy(), d_all.spread.to_numpy(), f_, calib, eq_w(d_all))
            print(f"\n[aspire] for comparison, band fitted on ALL {d_all.airfoil.nunique()} airfoils (suspect ones included): "
                  f"{f_}: {'k' if f_ == 'scale' else 'c'} = {p_:.4f}, mean band {band_of(d_all.spread.to_numpy(), f_, p_, calib).mean():.3f} Cp")
    d = d_all[~d_all.airfoil.isin(suspect)]
    lo_rows = []
    for n in sorted(d.airfoil.unique()):
        cal, tst = d[d.airfoil != n], d[d.airfoil == n]
        rec = {"airfoil": n, "cases": tst.case.nunique(), "layouts": len(tst)}
        for f_ in forms:
            p = band_fit(cal.rmsew_net.to_numpy(), cal.spread.to_numpy(), f_, calib, eq_w(cal))
            b = band_of(tst.spread.to_numpy(), f_, p, calib)
            rec[f"{f_}: holds"], rec[f"{f_}: mean band"] = float((tst.rmsew_net.to_numpy() <= b).mean()), float(b.mean())
        lo_rows.append(rec)
    lo = pd.DataFrame(lo_rows).set_index("airfoil")
    print(f"\n=== error band recalibrated on REAL data (main group), checked LEAVING ONE AIRFOIL OUT: calibrated on the other "
          f"airfoils (each AIRFOIL weighted equally), scored on this one; target {ASPIRE_COVER:.0%} ===\n"
          f" scale: band = k x spread;  floor: band = sqrt(({calib:.2f} x spread)^2 + c^2), c = the XFOIL-to-real gap\n" +
          lo.round(3).to_string())
    summary = {}
    for f_ in forms:
        holds_rows = float(np.average(lo[f"{f_}: holds"], weights=lo.layouts))
        summary[f_] = (holds_rows, float(lo[f"{f_}: holds"].mean()), float(np.average(lo[f"{f_}: mean band"], weights=lo.layouts)))
        print(f"  {f_}: holds in {holds_rows:.0%} of all layouts, {summary[f_][1]:.0%} averaged over airfoils; mean band "
              f"{summary[f_][2]:.3f} Cp")
    # the tunnel foil is a NEW airfoil, so the rule uses the share AVERAGED OVER AIRFOILS (not over layouts, which
    # one large data set dominates)
    ok_forms = [f_ for f_ in forms if summary[f_][1] >= ASPIRE_COVER - 0.05]
    choice = min(ok_forms, key=lambda f_: summary[f_][2]) if ok_forms else max(forms, key=lambda f_: summary[f_][1])
    p_all = band_fit(d.rmsew_net.to_numpy(), d.spread.to_numpy(), choice, calib, eq_w(d))
    print(f"  CHOSEN: '{choice}' ({'the narrower of the forms that hold, averaged over airfoils, within 5 points of the target' if ok_forms else 'NO form holds within 5 points of the target when averaged over airfoils: the one that holds most. The band is NOT yet trustworthy for a new airfoil'}); "
          f"fitted on {d.airfoil.nunique()} airfoils (equal weight each{'; suspect left out: ' + ', '.join(suspect) if suspect else ''}): "
          f"{'k' if choice == 'scale' else 'c'} = {p_all:.4f}")
    for n in suspect:
        t_ = d_all[d_all.airfoil == n]
        print(f"  the suspect airfoil {n} under this band: holds in {(t_.rmsew_net <= band_of(t_.spread.to_numpy(), choice, p_all, calib)).mean():.0%} of its layouts")
    if d.airfoil.value_counts().max() > 0.5 * len(d):
        print(f"  NOTE: {d.airfoil.value_counts().idxmax()} gives {d.airfoil.value_counts().max() / len(d):.0%} of the layouts; "
              f"every airfoil is weighted equally in the fit, but only {d.airfoil.nunique()} airfoils exist, so the band rests "
              "on few shapes")
    if finetune is not None:
        print("  NOTE (--finetune): this band is fitted on the OUT-OF-FOLD errors and spreads (each airfoil predicted by "
              "networks that never saw it), so it is the band for a NEW airfoil")
    cal_path = PLACE_DIR / f"aspire_calib_{tag}.npz"
    np.savez(cal_path, form=choice, param=p_all, k_xfoil=calib, cover=ASPIRE_COVER, holds_loao_layouts=summary[choice][0],
             holds_loao_airfoils=summary[choice][1],
             airfoils=np.array(sorted(d.airfoil.unique())), layouts=len(d), metric="chord-weighted withheld-tap Cp RMSE",
             suspect=np.array(suspect, dtype=str), made=time.strftime("%Y-%m-%d %H:%M"), **sweep_save)
    res["band_real"] = band_of(res.spread.to_numpy(), choice, p_all, calib)
    out_csv = PLACE_DIR / f"aspire_test_{tag}.csv"
    res.to_csv(out_csv, index=False)
    # ---- plots: one case per airfoil (main group, middle angle), first 16-tap layout
    plots = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
        print("[aspire] matplotlib not available: no plots")
    if plt is not None:
        for n in anames:
            dd = res[(res.airfoil == n) & (res.layout == "random16") & (res.draw == 0) & (res.group == "main")]
            if dd.empty:
                continue
            rec = dd.iloc[(dd.alpha - dd.alpha.median()).abs().argmin()]
            r = next(i for i, jb in enumerate(jobs) if kept[jb[0]]["case"] == rec.case and jb[1] == "random16" and jb[2] == 0)
            ci, _, _, sel, j = jobs[r]
            c = kept[ci]
            xs, cps = np.r_[c["x_up"], c["x_lo"]], np.r_[c["cp_up"], c["cp_lo"]]
            nu = len(c["x_up"])
            gu, gl = sel[sel < nu], sel[sel >= nu]
            xfit = xfoil_fit(*xf_tab[(c["uiuc"], xf_cache[ci][1])], xg, xs[gu], cps[gu], xs[gl], cps[gl], c["alpha"],
                             arc=arcs[c["uiuc"]])
            fig, ax = plt.subplots(figsize=(7, 4.6))
            for curve, lab, sty in ((pred[r], "network", "-"), (start[r], "physics start curve", ":"),
                                    (xf_cache[ci][0], f"XFOIL, given angle {c['alpha']:g} (Re {xf_cache[ci][1]:.0f})", "--"),
                                    (xfit[0], f"XFOIL, fitted angle {xfit[1]:g}", "-.")):
                if curve is not None:
                    curve = np.asarray(curve)
                    ln, = ax.plot(xg, curve[:NX], sty, lw=1.4, label=lab)
                    ax.plot(xg, curve[NX:], sty, lw=1.4, color=ln.get_color())
            held = np.setdiff1d(np.arange(len(xs)), sel)
            ax.plot(xs[sel], cps[sel], "ko", ms=5, label=f"measured, given ({len(sel)})")
            ax.plot(xs[held], cps[held], "o", mfc="none", mec="r", ms=5, label=f"measured, withheld ({len(held)})")
            ax.invert_yaxis()
            ax.set_xlabel("x/c")
            ax.set_ylabel("Cp (negative up)")
            ax.set_title(f"{c['airfoil']} ({n}, {c['split']}), Re {c['re']:.0f}, alpha {c['alpha']:g} deg. Withheld-tap error, "
                         f"chord-weighted: network {rec.rmsew_net:.3f}, XFOIL fitted angle {rec.rmsew_xfoilfit:.3f}, "
                         f"XFOIL given angle {rec.rmsew_xfoil:.3f}", fontsize=7)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            p_ = f"aspire_{n}_a{c['alpha']:g}{NET_FILES[out_version]}.png"
            fig.savefig(PLACE_DIR / p_, dpi=120)
            plt.close(fig)
            plots.append(p_)
    print(f"\nsaved in {PLACE_DIR}: {out_csv.name} (one row per case and layout), {cal_path.name} (the recalibrated error "
          f"band)" + (f", {len(plots)} plots: {', '.join(plots)}" if plots else "") + f"; total time {time.time() - t0:.0f} s")
    print("NOTE: whether the ASPIRE values carry tunnel-wall corrections is not known; the network "
          + ("takes the Reynolds number as an input (each case's own Re is given)" if st["re_ms"] else "has no Re input")
          + "; by the project rule these results tune the method and are not a reported test.")
    if finetune is not None:
        ft_decide(res, common, scheme, limits, version, out_version, final_nets, st, torch, finetune, sorted(set(A.airfoil)))


def ft_decide(res, common, scheme, limits, version, out_version, final_nets, st, torch, opts, trained_on):
    """--finetune: the out-of-fold networks against the networks they started from, on the SAME layouts (main group, all
    four curves present, as the plain run's tables); the decision; saving the networks fine-tuned on all airfoils; their
    scoring on the XFOIL test sets."""
    rms = lambda v: float(np.sqrt(np.nanmean(np.square(v))))
    d = res[(res.group == "main") & common & res.rmsew_netbase.notna()]
    print(f"\n{'=' * 118}\n=== FINE-TUNING RESULT: {version} as saved vs {out_version} LEAVING ONE AIRFOIL OUT (each airfoil "
          f"scored by networks that never saw it); main group, chord-weighted withheld-tap Cp error\n{'=' * 118}")
    lt = d[d.layout.isin(MAIN_LAYOUTS)].groupby("layout").agg(cases=("case", "nunique"), before=("rmsew_netbase", rms),
                                                               after=("rmsew_net", rms))
    lt["change"] = lt.after - lt.before
    print("--- per layout (RMS over layouts)\n" + lt.round(4).to_string())
    e = d[d.layout == "random16"]
    a2, b2 = e.rmsew_net.to_numpy() ** 2, e.rmsew_netbase.to_numpy() ** 2
    diff = rms(e.rmsew_net) - rms(e.rmsew_netbase)
    lo_c, hi_c = boot_diff_ci(e.case.to_numpy(), a2, b2)
    lo_a, hi_a = airfoil_boot_diff(e.airfoil.to_numpy(), a2, b2)
    print(f"--- 16 random taps: {version} {rms(e.rmsew_netbase):.4f} (the plain run's number), {out_version} out-of-fold "
          f"{rms(e.rmsew_net):.4f}; change {diff:+.4f}\n    95% interval of the change, whole CASES resampled: "
          f"[{lo_c:+.4f}, {hi_c:+.4f}];  whole AIRFOILS resampled ({e.airfoil.nunique()} airfoils): [{lo_a:+.4f}, {hi_a:+.4f}]")
    pa = e.groupby(["airfoil", "split"]).agg(cases=("case", "nunique"), before=("rmsew_netbase", rms), after=("rmsew_net", rms))
    pa["change"] = pa.after - pa.before
    print("--- per airfoil, 16 random taps\n" + pa.round(4).to_string())
    print(f"    every airfoil counted equally: {version} {pa.before.mean():.4f}, {out_version} {pa.after.mean():.4f}; "
          f"better on {int((pa.change < 0).sum())} of {len(pa)} airfoils")
    better = diff < 0 and hi_a < 0
    lim = "" if limits[1] > 0 or limits[2] > 0 else "_nolimits"
    opath = PLACE_DIR / f"placement_net_{scheme}{lim}{NET_FILES[out_version]}.pt"
    print(f"--- DECISION: {'BETTER' if better else 'NOT shown to be better'} (rule: the change is below 0 AND the whole "
          f"interval with airfoils resampled is below 0)")
    if not (better or opts.get("save_anyway")):
        print(f"    {opath.name} is NOT saved: keep using {version}. The out-of-fold result files above stay as the record "
              f"(--ft-save-anyway saves the networks regardless, for inspection only).")
        return
    mc.save_nets(torch, opath, final_nets, st["meta"], version=out_version, base=version, ncrit=st["ncrit"],
                 ncrit_files=st["ncrit_files"], finetuned_on=[str(n) for n in trained_on], ft_steps=int(opts["steps"]), ft_lr=FT_LR,
                 ft_batch=[FT_BATCH_ASPIRE, FT_BATCH_XFOIL], ft_better=bool(better),
                 calib_source=f"copied from the {version} networks; replaced by --placement-net-rescore",
                 made=time.strftime("%Y-%m-%d %H:%M"))
    print(f"    saved {opath} (the networks fine-tuned on ALL {len(trained_on)} main-group airfoils"
          + ("" if better else "; saved only because of --ft-save-anyway: NOT shown to be better") + ")")
    need = [md.GEN_NPZ, md.UIUC_NPZ]
    missing = [str(f_) for f_ in need if not Path(f_).exists()]
    if missing:
        print(f"    XFOIL test-set scoring skipped ({', '.join(missing)} not found). Run it later:  py ml_cohort.py "
              f"--placement-net-rescore --net-version {out_version}")
        return
    print(f"\n[finetune] now the {out_version} networks on the XFOIL test sets (ml_cohort.py --placement-net-rescore), which "
          "also stores their XFOIL error-band factor in the file:\n")
    mc.run_placement_net_rescore(scheme, limits, out_version)


def cluster_boot_cover(groups, covered, n_boot=ASPIRE_BOOT, seed=0):
    """95% interval of a coverage (share of covered rows), resampling WHOLE groups (airfoils): the rows of one airfoil are
    correlated, so resampling rows would give a falsely narrow interval. -> (low, high)."""
    df = pd.DataFrame({"g": groups, "c": np.asarray(covered, float)})
    s = df.groupby("g").c.agg(["sum", "count"])
    if len(s) < 2:
        return np.nan, np.nan
    idx = np.random.default_rng([SEED, 93, seed]).integers(0, len(s), (n_boot, len(s)))
    cov = s["sum"].to_numpy()[idx].sum(axis=1) / s["count"].to_numpy()[idx].sum(axis=1)
    return float(np.quantile(cov, 0.025)), float(np.quantile(cov, 0.975))


def airfoil_conformal(scores_by_airfoil, cover=ASPIRE_COVER):
    """Small-sample conformal band with AIRFOILS as the exchangeable units. Each airfoil's score is its own cover-quantile
    of the layout scores; the band parameter is the ceil((n + 1) cover)-th smallest of the n airfoil scores. Then, for a
    new airfoil from the same population, with probability >= cover at least a share cover of its layouts are inside.
    -> (parameter: inf when n is too small, worst airfoil's score, smallest n that gives a finite parameter)."""
    q = np.sort([float(np.quantile(np.asarray(s_, float), cover, method="higher")) for s_ in scores_by_airfoil])
    n = len(q)
    r = int(np.ceil((n + 1) * cover - 1e-12))
    n_min = next(m for m in range(1, 10000) if int(np.ceil((m + 1) * cover - 1e-12)) <= m)
    return (float(q[r - 1]) if 1 <= r <= n else np.inf), (float(q[-1]) if n else np.nan), n_min


def tap_band(k):
    return next((f"{a}-{b}" for a, b in COV_TAP_BANDS if a <= k <= b), "other")


def run_coverage(scheme="logical", version=NET_VERSION):
    """--coverage: both error bands checked against the errors already saved; no network is run."""
    tag = scheme + NET_FILES[version]
    rows = []                                                        # long table for coverage_<tag>.csv

    def add(table, group, band, level, cov, lo, hi, n_af, n_rows):
        rows.append(dict(table=table, group=group, band=band, level=level, coverage=cov, ci_low=lo, ci_high=hi,
                         airfoils=n_af, rows=n_rows))
    fmt = lambda c, lo, hi: f"{c:6.1%} [{lo:5.1%}, {hi:5.1%}]" if np.isfinite(lo) else f"{c:6.1%}"
    # ---------------- simulated band (XFOIL test airfoils)
    cand = [PLACE_DIR / f"placement_net_results_{tag}_rescore.csv", PLACE_DIR / f"placement_net_results_{tag}.csv"]
    res_p = next((f for f in cand if f.exists()), None)
    if res_p is None:
        raise SystemExit(f"none of {', '.join(str(c) for c in cand)} found: run  py ml_cohort.py --placement-net  first")
    npz_p = res_p.with_name(res_p.name.replace("placement_net_results_", "placement_net_").replace(".csv", ".npz"))
    p = pd.read_csv(res_p)
    p = p[p.layout == "predicted"].copy()
    p["e"] = np.sqrt(p.cpw_mse)
    p["ratio"] = p.e / np.maximum(p.spread, 1e-12)
    vr, ts = p[p.split.isin(VAL_SPLITS_ML)], p[p.split.isin(TEST_SPLITS_ML)]
    fac = {lv: max(float(np.quantile(d.ratio, lv, method="higher")) for _, d in vr.groupby("split")) for lv in COV_LEVELS}
    saved = float(np.load(npz_p, allow_pickle=False)["calib"]) if npz_p.exists() else np.nan
    same = "SAME" if abs(fac[0.9] - saved) < 1e-6 else "DIFFERENT: the results file is not the one the factor came from"
    print(f"=== COVERAGE CHECK ({tag}) ===\nsimulated: {res_p.name}, predicted layouts, one row = one airfoil and tap count "
          f"(its {int(p.n.median())} cases pooled), {p.airfoil.nunique()} airfoils; factor from the validation airfoils at 90%: "
          f"{fac[0.9]:.4f} (saved with the networks: {saved:.4f}, {same})")
    f90 = fac[0.9]
    ts = ts.assign(cov=ts.ratio <= f90, tb=ts.taps.map(tap_band))
    print("\n--- simulated band at 90%: share of (airfoil, tap count) rows covered, 95% interval resampling airfoils ---")
    tab = {}
    for sp_, d in ts.groupby("split"):
        lo, hi = cluster_boot_cover(d.airfoil, d["cov"])
        tab[(sp_, "all")] = fmt(d["cov"].mean(), lo, hi)
        add("sim_split_taps", sp_, "all", 0.9, d["cov"].mean(), lo, hi, d.airfoil.nunique(), len(d))
        for tb_, e_ in d.groupby("tb"):
            lo, hi = cluster_boot_cover(e_.airfoil, e_["cov"], seed=1)
            tab[(sp_, tb_)] = fmt(e_["cov"].mean(), lo, hi)
            add("sim_split_taps", sp_, tb_, 0.9, e_["cov"].mean(), lo, hi, e_.airfoil.nunique(), len(e_))
        pa = d.groupby("airfoil")["cov"].mean()
        tab[(sp_, "worst airfoil")] = f"{pa.min():6.1%} ({pa.idxmin()})"
        add("sim_worst_airfoil", sp_, pa.idxmin(), 0.9, pa.min(), np.nan, np.nan, 1, int((d.airfoil == pa.idxmin()).sum()))
    cols = ["all"] + [f"{a}-{b}" for a, b in COV_TAP_BANDS] + ["worst airfoil"]
    print(pd.DataFrame({c: {s_: tab.get((s_, c), "") for s_ in sorted(ts.split.unique())} for c in cols}).to_string())
    print("\n--- simulated reliability: factor refitted on validation at each level, coverage on the test splits (95% interval) ---")
    rel = {}
    for lv in COV_LEVELS:
        for sp_, d in ts.groupby("split"):
            c_ = d.ratio <= fac[lv]
            lo, hi = cluster_boot_cover(d.airfoil, c_, seed=2)
            rel[(lv, sp_)] = (float(c_.mean()), lo, hi)
            add("sim_reliability", sp_, "all", lv, float(c_.mean()), lo, hi, d.airfoil.nunique(), len(d))
    print(pd.DataFrame({sp_: {f"{lv:.0%} (factor {fac[lv]:.2f})": fmt(*rel[(lv, sp_)]) for lv in COV_LEVELS}
                        for sp_ in sorted(ts.split.unique())}).to_string())
    # ---------------- real-air band (ASPIRE)
    asp_p, cal_p = PLACE_DIR / f"aspire_test_{tag}.csv", PLACE_DIR / f"aspire_calib_{tag}.npz"
    if not (asp_p.exists() and cal_p.exists()):
        print(f"\n[coverage] {asp_p.name} or {cal_p.name} not found: real-air part skipped (run  py aspire_test.py  first)")
    else:
        z = np.load(cal_p, allow_pickle=False)
        form, p_all, k0 = str(z["form"]), float(z["param"]), float(z["k_xfoil"])
        suspect = [str(x) for x in z["suspect"]]
        r = pd.read_csv(asp_p)
        r = r[r.rmsew_net.notna()].copy()
        r["band_sim"] = k0 * r.spread
        r["band_rl"] = band_of(r.spread.to_numpy(), form, p_all, k0)
        score = lambda t: (t.rmsew_net / np.maximum(t.spread, 1e-12) if form == "scale" else
                           np.sqrt(np.maximum(t.rmsew_net ** 2 - (k0 * t.spread) ** 2, 0.0)))
        d_all = r[(r.group == "main") & r.layout.isin(MAIN_LAYOUTS)]
        d = d_all[~d_all.airfoil.isin(suspect)]
        eq_w = lambda t: 1.0 / t.airfoil.map(t.airfoil.value_counts()).to_numpy()
        print(f"\nreal air: {asp_p.name}, main group, layouts {', '.join(MAIN_LAYOUTS)}; band '{form}', "
              f"{'k' if form == 'scale' else 'c'} = {p_all:.4f} (from {cal_p.name}), simulated factor {k0:.4f}"
              + (f"; suspect left out: {', '.join(suspect)}" if suspect else ""))
        if abs(k0 - f90) > 1e-6 * max(f90, 1.0):
            print(f"WARNING: {cal_p.name} was made with factor {k0:.4f}, the results file gives {f90:.4f}: different networks")
        print("--- real air per airfoil: share of layouts inside each band. 'real, left out' = band refitted WITHOUT that "
              "airfoil (the honest number); 'real, in fit' includes it (optimistic) ---")
        per = []
        for n_ in sorted(d.airfoil.unique()):
            cal, tst = d[d.airfoil != n_], d[d.airfoil == n_]
            p_lo = band_fit(cal.rmsew_net.to_numpy(), cal.spread.to_numpy(), form, k0, eq_w(cal))
            b_lo = band_of(tst.spread.to_numpy(), form, p_lo, k0)
            rec = {"airfoil": n_, "layouts": len(tst), "simulated band": float((tst.rmsew_net <= tst.band_sim).mean()),
                   "real, left out": float((tst.rmsew_net.to_numpy() <= b_lo).mean()),
                   "real, in fit": float((tst.rmsew_net <= tst.band_rl).mean()), "mean real band": float(b_lo.mean())}
            per.append(rec)
            for b_ in ("simulated band", "real, left out", "real, in fit"):
                add("real_airfoil", n_, b_, ASPIRE_COVER, rec[b_], np.nan, np.nan, 1, len(tst))
        per = pd.DataFrame(per).set_index("airfoil")
        print(per.round(3).to_string())
        avg = float(per["real, left out"].mean())
        print(f"  left out: {avg:.0%} averaged over airfoils (saved: {float(z['holds_loao_airfoils']):.0%}), lowest "
              f"{per['real, left out'].min():.0%} ({per['real, left out'].idxmin()}), highest {per['real, left out'].max():.0%}")
        add("real_left_out_mean", "main", "real", ASPIRE_COVER, avg, np.nan, np.nan, len(per), len(d))
        k_formal, k_worst, n_min = airfoil_conformal([score(d[d.airfoil == n_]).to_numpy() for n_ in sorted(d.airfoil.unique())])
        kname = "k" if form == "scale" else "c"
        print(f"--- small-sample correction, airfoils as the units ({d.airfoil.nunique()} airfoils, target {ASPIRE_COVER:.0%}) ---\n"
              f"  formal band ({kname}): " + ("UNBOUNDED" if not np.isfinite(k_formal) else f"{k_formal:.4f}") +
              f": a finite band with this guarantee needs at least {n_min} airfoils (n / (n + 1) >= {ASPIRE_COVER:g}).\n"
              f"  worst airfoil's own {ASPIRE_COVER:.0%} value: {kname} = {k_worst:.4f} (current {kname} = {p_all:.4f}, "
              f"{k_worst / p_all:.2f} x). Use it as the conservative real-air band until {n_min} or more airfoils "
              "(the RVCE foils included) are measured.")
        add("real_small_sample", "main", "formal", ASPIRE_COVER, k_formal, np.nan, np.nan, d.airfoil.nunique(), len(d))
        add("real_small_sample", "main", "worst_airfoil", ASPIRE_COVER, k_worst, np.nan, np.nan, d.airfoil.nunique(), len(d))
        sw = r[(r.group == "main") & ~r.airfoil.isin(suspect) & r.layout.str.startswith("random")]
        sw = sw.assign(tb=sw.taps_given.map(tap_band))
        print("--- real air by tap count (random layouts, main group; real band as fitted, so in-sample) ---")
        tb_tab = {}
        for tb_, e_ in sw.groupby("tb"):
            for b_, col in (("simulated band", "band_sim"), ("real band (in fit)", "band_rl")):
                c_ = e_.rmsew_net <= e_[col]
                lo, hi = cluster_boot_cover(e_.airfoil, c_, seed=3)
                tb_tab[(tb_, b_)] = fmt(float(c_.mean()), lo, hi)
                add("real_taps", tb_, b_, ASPIRE_COVER, float(c_.mean()), lo, hi, e_.airfoil.nunique(), len(e_))
        order_tb = sorted(sw.tb.unique(), key=lambda t: int(t.split("-")[0]) if t[0].isdigit() else 99)
        print(pd.DataFrame({b_: {tb_: tb_tab.get((tb_, b_), "") for tb_ in order_tb}
                            for b_ in ("simulated band", "real band (in fit)")}).to_string())
        out_g = r[(r.group == "outside") & r.layout.isin(MAIN_LAYOUTS)]
        if len(out_g):
            print("--- real air OUTSIDE the training range: cases at Re or angles the networks never saw (mostly the SAME "
                  "airfoils, so new conditions, not new shapes); these cases were not in the band fit ---")
            for b_, col in (("simulated band", "band_sim"), ("real band", "band_rl")):
                c_ = out_g.rmsew_net <= out_g[col]
                lo, hi = cluster_boot_cover(out_g.airfoil, c_, seed=4)
                print(f"  {b_:15s} {fmt(float(c_.mean()), lo, hi)}  ({out_g.airfoil.nunique()} airfoils, {len(out_g)} layouts)")
                add("real_outside", "outside", b_, ASPIRE_COVER, float(c_.mean()), lo, hi, out_g.airfoil.nunique(), len(out_g))
    out_csv = PLACE_DIR / f"coverage_{tag}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 5.0))
        ax.plot([0.4, 1.0], [0.4, 1.0], color="0.6", lw=1, label="perfect calibration")
        for j, sp_ in enumerate(sorted(ts.split.unique())):
            c_ = np.array([rel[(lv, sp_)] for lv in COV_LEVELS])
            off = (j - 1.5) * 0.006
            ax.errorbar(np.array(COV_LEVELS) + off, c_[:, 0], yerr=[c_[:, 0] - c_[:, 1], c_[:, 2] - c_[:, 0]], marker="o", ms=4,
                        capsize=2, lw=1, label=sp_)
        ax.set_xlabel("nominal coverage (factor fitted on validation airfoils)")
        ax.set_ylabel("observed coverage on test airfoils")
        ax.set_title(f"Reliability of the simulated error band ({tag})\n95% intervals resample whole airfoils", fontsize=9)
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(0.3, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout()
        png = PLACE_DIR / f"coverage_{tag}.png"
        fig.savefig(png, dpi=150)
        plt.close(fig)
        print(f"\nsaved in {PLACE_DIR}: {out_csv.name} (every table, long format) and {png.name} (reliability plot)")
    except Exception as e:
        print(f"\nsaved {out_csv}; plot not made ({type(e).__name__}: {e})")


TUNNEL_DIR = Path("data/ml_out/tunnel")             # outputs of --tunnel
TUNNEL_A_TOL, TUNNEL_V_TOL = 0.15, 1.0             # deg, m/s: consecutive settled frames within these form ONE setting
TUNNEL_MIN_FRAMES = 5                              # a setting needs at least this many settled frames
TUNNEL_SUSPECT = 5.0                               # a tap whose frame-to-frame scatter is above this times the median tap's
TUNNEL_SUSPECT_MIN = 0.02                          # (and above this Cp) is SUSPECT: listed, and left out of input and scoring
TUNNEL_DRAWS = 10                                  # random layouts per setting and tap count
TUNNEL_TARGETS = (0.1, 0.05, 0.03)                 # chord-weighted Cp error targets of the tap-count table
NCRIT_GRID = tuple(float(n) for n in range(1, 13))  # Ncrit values XFOIL is run at (Mack: 1 ~ Tu 1.5 %, 12 ~ Tu 0.02 %)
NCRIT_ALPHA = (-4.0, 10.0)                         # free-air angles used in the Ncrit fit (attached flow: XFOIL is reliable)
NCRIT_A0_MAX = 3.0                                 # deg: the angle offset alpha0 is searched within +-this
NCRIT_RE_ROUND = 5000.0                            # XFOIL is run at each setting's Re rounded to this
NCRIT_BOOT = 200                                   # bootstrap resamples of the settings for the Ncrit interval
NCRIT_FLAT = 0.05                                  # Ncrit 'not identifiable' when the fit error varies by less than this
                                                   # share over the whole grid
MACK = (8.43, 2.4)                                 # Ncrit = -8.43 - 2.4 ln(Tu)  (Mack; as in the XFOIL documentation)


def _twin(chord_mm):
    """wind_tunnel_twin.py imported for its recording, seal and wall-correction functions (one source of truth). It reads
    --tap-map, --chord-mm and --balance from the command line when imported, so only --chord-mm is passed to it."""
    import os
    import sys
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    keep = sys.argv
    sys.argv = [keep[0], "--chord-mm", f"{chord_mm:g}"]
    try:
        import wind_tunnel_twin as tw
    finally:
        sys.argv = keep
    return tw


def read_recording(path, tw):
    """A recording of wind_tunnel_twin.py -> dict: seal state, tap stations (x/c, from the file's own #x_upper and
    #x_lower lines), the settled frames (alpha, speed, q, CL, CD, Cm, balance, tap Cp) and counts of what was left out.
    A file whose seal does not match is REFUSED (it was changed after recording)."""
    seal = tw.check_seal(str(path))
    if seal == "MODIFIED":
        raise SystemExit(f"{path}: SEAL MISMATCH: the file was changed or cut short after it was recorded; not used")
    xs, lines = {}, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            if ln.startswith("#"):
                part = [s.strip() for s in ln[1:].strip().split(",")]
                if part and part[0] in ("x_upper", "x_lower"):
                    xs[part[0]] = np.array([float(v) for v in part[1:] if v])
            elif ln.strip():
                lines.append(ln)
    if set(xs) != {"x_upper", "x_lower"}:
        raise SystemExit(f"{path}: no #x_upper / #x_lower lines: not a wind_tunnel_twin.py recording")
    from io import StringIO
    d = pd.read_csv(StringIO("".join(lines)))
    up = [c for c in d.columns if c.startswith("Cp_U")]
    lo = [c for c in d.columns if c.startswith("Cp_L")]
    if len(up) != len(xs["x_upper"]) or len(lo) != len(xs["x_lower"]):
        raise SystemExit(f"{path}: {len(up)} + {len(lo)} tap columns but {len(xs['x_upper'])} + {len(xs['x_lower'])} stations")
    need = ["alpha_deg", "speed_ms", "q_pa", "settled", "CL", "CD", "Cm"] + up + lo
    num = d[need].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(num.to_numpy(float)).all(axis=1)
    unsettled = (~bad) & (num.settled.fillna(0).to_numpy() == 0)
    keep = ~bad & ~unsettled
    bal = None
    if all(c in d.columns for c in ("bal_CL", "bal_CD", "bal_Cm")):
        bal = d[["bal_CL", "bal_CD", "bal_Cm"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)[keep]
    return dict(path=str(path), seal=seal, xu=xs["x_upper"], xl=xs["x_lower"], alpha=num.alpha_deg.to_numpy(float)[keep],
                speed=num.speed_ms.to_numpy(float)[keep], q=num.q_pa.to_numpy(float)[keep],
                loads=num[["CL", "CD", "Cm"]].to_numpy(float)[keep], bal=bal, cp=num[up + lo].to_numpy(float)[keep],
                n_rows=len(d), n_bad=int(bad.sum()), n_unsettled=int(unsettled.sum()))


def group_settings(rec, min_frames=TUNNEL_MIN_FRAMES):
    """Consecutive settled frames whose angle and speed stay within TUNNEL_A_TOL and TUNNEL_V_TOL of the run's first frame
    form one setting (a repeat of the same angle later is a separate setting: it shows the repeatability). -> (settings,
    short runs left out). Each setting: mean and frame-to-frame standard deviation of every tap, and the mean of the rest."""
    a, v = rec["alpha"], rec["speed"]
    runs, start = [], 0
    for i in range(1, len(a) + 1):
        if i == len(a) or abs(a[i] - a[start]) > TUNNEL_A_TOL or abs(v[i] - v[start]) > TUNNEL_V_TOL:
            runs.append((start, i))
            start = i
    sets, short = [], []
    for s, e in runs:
        if e - s < min_frames:
            short.append((round(float(a[s:e].mean()), 2), round(float(v[s:e].mean()), 1), e - s))
            continue
        cp = rec["cp"][s:e]
        b = None if rec["bal"] is None else rec["bal"][s:e]
        sets.append(dict(file=Path(rec["path"]).name, alpha=float(a[s:e].mean()), speed=float(v[s:e].mean()),
                         q=float(rec["q"][s:e].mean()), frames=e - s, cp=cp.mean(axis=0), cp_sd=cp.std(axis=0, ddof=1),
                         loads=rec["loads"][s:e].mean(axis=0),
                         bal=None if b is None or not np.isfinite(b).all() else b.mean(axis=0)))
    return sets, short


def placement_from_ranking(rank_x, rank_up, x_up, x_lo, usable, k):
    """The model's ranked positions (best first; x/c and surface) -> k EXISTING taps: each ranked position takes the
    nearest still-unused usable tap on its surface. -> (tap indices into [upper..., lower...], mean |move| in x/c), or
    (None, nan) when fewer than k usable taps exist."""
    nu = len(x_up)
    xs = np.r_[x_up, x_lo]
    is_up = np.arange(len(xs)) < nu
    free = set(int(i) for i in usable)
    if len(free) < k:
        return None, np.nan
    pick, moves = [], []
    for xr, ur in zip(rank_x, rank_up):
        cand = [i for i in free if is_up[i] == bool(ur)]
        if not cand:
            continue
        j = min(cand, key=lambda i: abs(xs[i] - xr))
        pick.append(j)
        moves.append(abs(xs[j] - xr))
        free.discard(j)
        if len(pick) == k:
            return np.sort(np.array(pick)), float(np.mean(moves))
    return None, np.nan


def _xfoil_job(job):
    """One XFOIL table for --tunnel: a foil at one Re and one Ncrit, swept up from 0 deg and down from 0 deg in two
    continuous sessions (as xfoil_core.run_case). -> (re, ncrit, angles, Cp curves (n, 100) on xfoil_core.XG, CL)."""
    import shutil
    import tempfile as tf
    import xfoil_core as xc
    dat, re, ncrit, lo, hi = job
    rows = []
    with tf.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        shutil.copy(dat, tmp / "foil.dat")
        up = np.round(np.arange(0.0, hi + 1e-9, 0.5), 1)
        dn = np.round(np.arange(0.0, lo - 1e-9, -0.5), 1)
        for idx, al in enumerate((up, dn)):
            if len(al) > (1 if idx else 0):
                r_, _ = xc.run_sweep(tmp, re, ncrit, al, idx)
                have = {r[0] for r in rows}
                rows += [r for r in r_ if r[0] not in have]
    rows.sort(key=lambda r: r[0])
    if not rows:
        return re, ncrit, np.zeros(0), np.zeros((0, 2 * NX)), np.zeros(0)
    return (re, ncrit, np.array([r[0] for r in rows]), np.array([r[4] for r in rows], dtype=np.float64),
            np.array([r[1] for r in rows]))


def table_at(alphas, curves, a, max_gap=ASPIRE_XFOIL_DA):
    """XFOIL Cp curve at angle a, linear between the two nearest converged angles (at most max_gap apart). -> curve or None."""
    k = np.searchsorted(alphas, a)
    if 0 < k < len(alphas) and alphas[k] - alphas[k - 1] <= max_gap + 1e-9:
        w = (a - alphas[k - 1]) / (alphas[k] - alphas[k - 1])
        return (1 - w) * curves[k - 1] + w * curves[k]
    near = np.flatnonzero(np.abs(alphas - a) < 1e-9)
    return curves[near[0]] if len(near) else None


def ncrit_fit(tables, meas, grid=NCRIT_GRID, a0_max=NCRIT_A0_MAX, n_boot=NCRIT_BOOT, seed=0):
    """Fit of Ncrit and the angle offset alpha0 to measured taps. tables[(re, ncrit)] = (angles, curves on the 100-point
    grid); meas = list of settings, each dict(re, alpha, xu, cpu, xl, cpl, w, read) with w the chord weights of the taps and
    read(curve) -> the curve at the taps. J(N, a0) = mean over settings of the chord-weighted squared Cp difference
    between the taps and XFOIL at (alpha + a0, Re, N). For each N the best a0 (step 0.05 deg within +-a0_max); the best N
    by a parabola through the best grid point and its neighbours; a 95% interval by resampling the settings.
    Settings whose XFOIL curves do not cover alpha +- a0_max at every N are left out (listed). -> dict."""
    a0s = np.round(np.arange(-a0_max, a0_max + 1e-9, 0.05), 3)
    use, left = [], []
    for i, m in enumerate(meas):
        ok = True
        for n in grid:
            t = tables.get((m["re"], n))
            if t is None or any(table_at(t[0], t[1], m["alpha"] + a0) is None for a0 in a0s[::10]):
                ok = False
                break
        (use if ok else left).append(i)
    if len(use) < 3:
        return dict(ok=False, why=f"only {len(use)} settings have converged XFOIL curves at every Ncrit", left=left)
    # squared error of every used setting at every N and a0 on the a0 grid: E[n, a0, s]
    E = np.full((len(grid), len(a0s), len(use)), np.nan)
    for gi, n in enumerate(grid):
        for si, i in enumerate(use):
            m = meas[i]
            t = tables[(m["re"], n)]
            for ai, a0 in enumerate(a0s):
                c = table_at(t[0], t[1], m["alpha"] + a0)
                if c is not None:
                    pu, pl = m["read"](c)
                    E[gi, ai, si] = float((m["w"] * (np.r_[pu, pl] - np.r_[m["cpu"], m["cpl"]]) ** 2).sum())

    def solve(cols):
        J = np.nanmean(E[:, :, cols], axis=2)                   # (N, a0)
        jn = np.nanmin(J, axis=1)
        a0n = a0s[np.nanargmin(J, axis=1)]
        b = int(np.nanargmin(jn))
        n_best = grid[b]
        if 0 < b < len(grid) - 1:
            y0, y1, y2 = jn[b - 1], jn[b], jn[b + 1]
            den = y0 - 2 * y1 + y2
            if den > 0:
                n_best = grid[b] + 0.5 * (y0 - y2) / den * (grid[b + 1] - grid[b])
        return jn, a0n, float(n_best), b
    jn, a0n, n_best, b = solve(np.arange(len(use)))
    rg = np.random.default_rng([SEED, 97, seed])
    boots = np.array([solve(rg.integers(0, len(use), len(use)))[2] for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    flat = (np.nanmax(jn) - np.nanmin(jn)) / max(np.nanmin(jn), 1e-30) < NCRIT_FLAT
    edge = b in (0, len(grid) - 1)
    a0_best = float(np.interp(n_best, grid, a0n))
    tu = lambda n: 100.0 * np.exp(-(n + MACK[0]) / MACK[1])
    return dict(ok=True, grid=np.array(grid), J=jn, a0=a0n, ncrit=n_best, ci=(float(lo), float(hi)), a0_best=a0_best,
                tu=tu(n_best), tu_ci=(tu(float(hi)), tu(float(lo))), flat=bool(flat), edge=bool(edge),
                j9=float(np.interp(9.0, grid, jn)), used=use, left=left, rms_best=float(np.sqrt(np.nanmin(jn))))


def custom_net_inputs(mc_, torch, dev, st, x, y, xg):
    """Network inputs for a shape that is not in the training data (the tunnel foil): panel speeds on the stored grid
    and the reliability check, exactly as ml_cohort / the twin's MLTwin.set_foil. -> (inputs, unreliable flag)."""
    v0, v90 = mc_.panel_speeds(x, y, xg)
    a, b = mc_.panel_speeds(x, y, xg, 2 * mc_.PANELS)
    chk = np.radians([0.0, 5.0, 10.0])[:, None]
    c1, c2 = 1 - (np.cos(chk) * v0 + np.sin(chk) * v90) ** 2, 1 - (np.cos(chk) * a + np.sin(chk) * b) ** 2
    bad = not (np.isfinite(c1).all() and np.abs(c1 - c2).mean() <= mc_.PANEL_CHECK_TOL)
    inp = net_parts(torch, dev, np.asarray(v0)[None], np.asarray(v90)[None], np.array([bad]), st["mu"], st["out_scale"],
                    st["alpha_ms"], st["re_ms"], st["fit_range"])
    return inp, bad


def run_tunnel(recordings, foil, scheme="logical", version=NET_VERSION, chord_mm=CHORD_MM, do_ncrit=True):
    """--tunnel: the RVCE (or any) tunnel recordings of ONE foil. Steps: seal check and settled frames -> settings ->
    free-air taps (Allen-Vincenti, the twin's own functions) -> the Ncrit and alpha0 fit (XFOIL, unless --no-ncrit) ->
    withheld-tap test of the network for every tap count (random layouts and the model's placement mapped to the
    existing taps) against the physics start curve and XFOIL with a fitted angle -> error bands -> forces against the
    balance. Nothing is trained."""
    import ml_cohort as mc_
    t0 = time.time()
    tw = _twin(chord_mm)
    foil = Path(foil)
    stem = foil.stem
    TUNNEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== TUNNEL TEST of {foil.name} ({len(recordings)} recording(s)); chord {chord_mm:g} mm; trains nothing ===")
    recs = []
    for p in recordings:
        r = read_recording(p, tw)
        print(f"  {Path(p).name}: seal {r['seal']}{'  (NOT SEALED: cannot be checked for later changes)' if r['seal'] != 'verified' else ''}; "
              f"{r['n_rows']} frames, {r['n_bad']} unreadable, {r['n_unsettled']} not settled (left out)")
        recs.append(r)
    xu, xl = recs[0]["xu"], recs[0]["xl"]
    for r in recs[1:]:
        if not (np.allclose(r["xu"], xu) and np.allclose(r["xl"], xl)):
            raise SystemExit(f"{r['path']} has other tap stations than {recs[0]['path']}: one foil and one tap map per run")
    nu, nt = len(xu), len(xu) + len(xl)
    sets, short = [], []
    for r in recs:
        s_, sh_ = group_settings(r)
        sets += s_
        short += sh_
    if short:
        print(f"[tunnel] {len(short)} runs of settled frames shorter than {TUNNEL_MIN_FRAMES} frames left out (alpha, speed, frames): "
              + ", ".join(str(t) for t in short))
    if not sets:
        raise SystemExit("no setting with enough settled frames")
    # ---- suspect taps (scatter far above the others), listed and left out
    sd = np.median(np.array([s["cp_sd"] for s in sets]), axis=0)
    susp = np.flatnonzero((sd > TUNNEL_SUSPECT * np.median(sd)) & (sd > TUNNEL_SUSPECT_MIN))
    labels = [f"U{i + 1}" for i in range(nu)] + [f"L{i + 1}" for i in range(len(xl))]
    if len(susp):
        print(f"[tunnel] SUSPECT taps (scatter above {TUNNEL_SUSPECT:g} x the median tap's {np.median(sd):.4f}): "
              + ", ".join(f"{labels[i]} (x/c {np.r_[xu, xl][i]:.3f}, {sd[i]:.4f})" for i in susp) + "; left out of input and scoring")
    # ---- free air: the twin's Allen-Vincenti correction of the taps, then incompressible-equivalent (x beta)
    name_, ctrl, _ = tw.read_dat(str(foil))
    pm = tw.PanelModel(*ctrl)
    lam = tw.shape_factor(pm)
    for s in sets:
        mach = s["speed"] / tw.A_SOUND
        cl, cd, cm = s["loads"]
        info = tw.wall_correct_cp(xu, s["cp"][:nu], xl, s["cp"][nu:], cl, cd, cm, s["alpha"], mach, lam)
        beta = tw.pg_beta(s["speed"])
        s.update(alpha_f=float(info["alpha"]), cpf=np.r_[info["cpu"], info["cpl"]] * beta, re=s["speed"] * tw.CHORD / tw.NU,
                 mach=mach, q_ratio=float(info["q_ratio"]), beta=beta)
        wc = tw.wall_corrections(cl, cd, cm, s["alpha"], mach, lam)
        s["free_loads"] = np.array([float(wc["cl"]), float(wc["cd"]), float(wc["cm"])])
        if s["bal"] is not None:
            wb = tw.wall_corrections(*s["bal"], s["alpha"], mach, lam)
            s["free_bal"] = np.array([float(wb["cl"]), float(wb["cd"]), float(wb["cm"])])
        else:
            s["free_bal"] = None
    st_tab = pd.DataFrame([{"file": s["file"], "alpha rig": s["alpha"], "alpha free air": s["alpha_f"], "speed": s["speed"],
                            "Re": s["re"], "frames": s["frames"], "tap scatter (median sd)": float(np.median(s["cp_sd"])),
                            "q'/q": s["q_ratio"], "balance": s["bal"] is not None} for s in sets])
    print(f"\n=== {len(sets)} settings (wall-corrected with Lambda {lam:.3f}; Re = V c / nu at the twin's air state) ===\n"
          + st_tab.round(4).to_string())
    if (st_tab.Re < ASPIRE_RE_MAIN[0]).any() or (st_tab.Re > ASPIRE_RE_MAIN[1]).any():
        print(f"NOTE: settings outside Re {ASPIRE_RE_MAIN[0]:.0e}-{ASPIRE_RE_MAIN[1]:.0e} (the training range) are extrapolation")
    x, y = read_contour(foil)
    arc = arc_maps(x, y)
    z = np.load(md.UIUC_NPZ)
    xg = z["xg"].astype(np.float64)
    read = lambda c, xu_=xu, xl_=xl: curve_at(np.asarray(c, np.float64), xg, xu_, xl_, arc)
    good = np.setdiff1d(np.arange(nt), susp)
    # ---- Ncrit and alpha0 (XFOIL on THIS foil only)
    fit = None
    tables = {}
    if do_ncrit:
        fs = [s for s in sets if NCRIT_ALPHA[0] <= s["alpha_f"] <= NCRIT_ALPHA[1]]
        res_ = sorted({float(np.round(s["re"] / NCRIT_RE_ROUND) * NCRIT_RE_ROUND) for s in sets})
        lo_a = min(s["alpha_f"] for s in sets) - NCRIT_A0_MAX - ASPIRE_FIT_SPAN
        hi_a = max(s["alpha_f"] for s in sets) + NCRIT_A0_MAX + 1.0
        jobs = [(str(foil), r_, n, max(lo_a, -10.0), min(hi_a, 25.0)) for r_ in res_ for n in NCRIT_GRID]
        print(f"\n[tunnel] XFOIL on {foil.name}: {len(res_)} Re x {len(jobs) // max(len(res_), 1)} Ncrit = {len(jobs)} tables "
              f"(angles {max(lo_a, -10.0):.1f} to {min(hi_a, 25.0):.1f} deg); runs on every CPU core but two ...")
        from concurrent.futures import ProcessPoolExecutor
        import xfoil_core as xc
        if not np.allclose(xc.XG, xg):
            raise SystemExit("xfoil_core.XG is not the stored grid of dataset_uiuc.npz: the XFOIL tables would be misread")
        with ProcessPoolExecutor(max_workers=xc.MAX_WORKERS) as ex:
            for r_, n, al, cv, _ in ex.map(_xfoil_job, jobs):
                tables[(r_, n)] = (al, cv)
        empty = [(r_, n) for (r_, n), (al, _) in tables.items() if len(al) == 0]
        if empty:
            print(f"[tunnel] XFOIL gave NO converged angle for {len(empty)} tables: {empty}")
        meas = []
        for s in fs:
            k_ = good
            ku, kl = k_[k_ < nu], k_[k_ >= nu]
            wu, wl = cell_weights(xu[ku]), cell_weights(xl[kl - nu])
            w = np.r_[wu, wl] / 2.0
            meas.append(dict(re=float(np.round(s["re"] / NCRIT_RE_ROUND) * NCRIT_RE_ROUND), alpha=s["alpha_f"],
                             cpu=s["cpf"][ku], cpl=s["cpf"][kl], w=w,
                             read=lambda c, ku=ku, kl=kl: curve_at(np.asarray(c, np.float64), xg, xu[ku], xl[kl - nu], arc)))
        fit = ncrit_fit(tables, meas)
        if not fit["ok"]:
            print(f"[tunnel] Ncrit fit NOT possible: {fit['why']}")
        else:
            if fit["left"]:
                print(f"[tunnel] {len(fit['left'])} settings left out of the Ncrit fit (XFOIL did not converge around their angle)")
            print(f"\n=== Ncrit and angle offset (fit on {len(fit['used'])} settings at free-air {NCRIT_ALPHA[0]:g} to {NCRIT_ALPHA[1]:g} deg) ===\n"
                  + pd.DataFrame({"Ncrit": fit["grid"], "chord-weighted Cp RMS": np.sqrt(fit["J"]), "best alpha0": fit["a0"]}).round(4).to_string(index=False))
            g0, g1 = fit["grid"][0], fit["grid"][-1]
            verdict = ("NOT IDENTIFIABLE: the fit error hardly changes with Ncrit (report no Ncrit)" if fit["flat"] else
                       f"AT THE EDGE of the grid: the true value may lie outside {g0:g}-{g1:g}" if fit["edge"] else
                       f"only an UPPER bound can be reported: Ncrit <= {fit['ci'][1]:.1f} (95%), i.e. Tu >= {fit['tu_ci'][0]:.2f} %"
                       if fit["ci"][0] <= g0 + 1e-9 and fit["ci"][1] < g1 - 1e-9 else
                       f"only a LOWER bound can be reported: Ncrit >= {fit['ci'][0]:.1f} (95%), i.e. Tu <= {fit['tu_ci'][1]:.3f} %"
                       if fit["ci"][1] >= g1 - 1e-9 and fit["ci"][0] > g0 + 1e-9 else
                       "NOT IDENTIFIABLE: the 95% interval spans the whole grid" if fit["ci"][0] <= g0 + 1e-9 else "identified")
            print(f"  Ncrit = {fit['ncrit']:.2f}  (95% interval {fit['ci'][0]:.2f} to {fit['ci'][1]:.2f}, resampling settings): {verdict}\n"
                  f"  Tu (Mack) = {fit['tu']:.3f} %  (interval {fit['tu_ci'][0]:.3f} to {fit['tu_ci'][1]:.3f} %)\n"
                  f"  angle offset alpha0 = {fit['a0_best']:+.2f} deg (this mounting only; it does not carry over to another foil)\n"
                  f"  Cp RMS at the best Ncrit {fit['rms_best']:.4f} vs {np.sqrt(fit['j9']):.4f} at Ncrit 9 (the training value)")
            others = [p for p in TUNNEL_DIR.glob("*_ncrit.npz") if p.stem != f"{stem}_ncrit"]
            for p in others:
                o = np.load(p, allow_pickle=False)
                if bool(o["ok"]):
                    n_o = float(o["ncrit"])
                    print(f"  TRANSFER from {p.stem[:-6]}: its Ncrit {n_o:.2f} gives Cp RMS {np.sqrt(np.interp(n_o, fit['grid'], fit['J'])):.4f} "
                          f"here (own best {fit['rms_best']:.4f}, Ncrit 9 {np.sqrt(fit['j9']):.4f}); its interval "
                          f"{float(o['ci_lo']):.2f}-{float(o['ci_hi']):.2f} {'contains' if float(o['ci_lo']) <= fit['ncrit'] <= float(o['ci_hi']) else 'does NOT contain'} this foil's {fit['ncrit']:.2f}")
        np.savez(TUNNEL_DIR / f"{stem}_ncrit.npz", ok=bool(fit and fit["ok"]), **({} if not (fit and fit["ok"]) else dict(
            grid=fit["grid"], J=fit["J"], a0=fit["a0"], ncrit=fit["ncrit"], ci_lo=fit["ci"][0], ci_hi=fit["ci"][1],
            a0_best=fit["a0_best"], tu=fit["tu"], flat=fit["flat"], edge=fit["edge"], made=time.strftime("%Y-%m-%d %H:%M"))))
    # ---- network: inputs for this shape, layouts, prediction
    ppath = PLACE_DIR / f"placement_net_{scheme}{NET_FILES[version]}.pt"
    torch, dev = load_torch()
    nets, st = load_nets(torch, dev, ppath)
    calib = st["calib"]
    inputs, bad_shape = custom_net_inputs(mc_, torch, dev, st, x, y, xg)
    if bad_shape:
        print("[tunnel] the panel method is UNRELIABLE for this shape: the network starts from the mean training curve")
    ju, du, uu = aspire_snap(xu, True, xg)
    jl, dl, ul = aspire_snap(xl, False, xg)
    j_all, use = np.r_[ju, jl], np.r_[uu, ul]
    use[susp] = False
    use_up, use_lo = np.flatnonzero(use[:nu]), nu + np.flatnonzero(use[nu:])
    rank_p = next((f for f in (PLACE_DIR / f"new_{stem}_taps.csv", PLACE_DIR / f"{stem}_taps.csv") if f.exists()),
                  PLACE_DIR / f"new_{stem}_taps.csv")                # written by  py ml_cohort.py --placement-for <foil>
    ranking = pd.read_csv(rank_p) if rank_p.exists() else None
    if ranking is None:
        print(f"[tunnel] {rank_p.name} not found: no 'model placement' layouts (make it with  py ml_cohort.py --placement-for {foil})")
    rng = np.random.default_rng([SEED, 98])
    jobs = []
    for si, s in enumerate(sets):
        for k in TAP_COUNTS:
            if len(good) - k < ASPIRE_MIN_HELD:
                continue
            for d_ in range(TUNNEL_DRAWS):
                sel = surface_layout(rng, use_up, use_lo, k)
                if sel is not None:
                    jobs.append((si, "random", d_, sel, np.nan))
            if ranking is not None:
                sel, mv = placement_from_ranking(ranking.x_c.to_numpy(), (ranking.surface == "upper").to_numpy(), xu, xl,
                                                 np.r_[use_up, use_lo], k)
                if sel is not None:
                    jobs.append((si, "model placement", 0, sel, mv))
        jobs.append((si, "all taps", 0, np.r_[use_up, use_lo], np.nan))
    readings = np.zeros((len(jobs), 2 * NX), dtype=np.float32)
    masks = np.zeros((len(jobs), len(CAND)), dtype=bool)
    alpha = np.zeros(len(jobs), dtype=np.float32)
    lre = np.zeros(len(jobs), dtype=np.float32)
    for r, (si, _, _, sel, _) in enumerate(jobs):
        readings[r, j_all[sel]] = sets[si]["cpf"][sel]
        masks[r, np.searchsorted(CAND, j_all[sel])] = True
        alpha[r], lre[r] = sets[si]["alpha_f"], np.log10(sets[si]["re"])
    pred, spread, fitn, start = net_predict(torch, dev, nets, inputs, st["out_scale"], readings, masks, np.zeros(len(jobs), np.int64),
                                            alpha, return_base=True, lre=lre if st["re_ms"] else None)
    cn_net, cm_net = mc_.force_integrals(pred, xg)
    cal_p = PLACE_DIR / f"aspire_calib_{scheme}{NET_FILES[version]}.npz"
    rb = None
    if cal_p.exists():
        zc = np.load(cal_p, allow_pickle=False)
        if abs(float(zc["k_xfoil"]) - calib) <= 1e-6 * max(calib, 1.0):
            rb = (str(zc["form"]), float(zc["param"]), float(zc["k_xfoil"]))
        else:
            print(f"[tunnel] {cal_p.name} belongs to other networks (factor {float(zc['k_xfoil']):.4f} vs {calib:.4f}): no real-air band")
    xs = np.r_[xu, xl]
    is_up = np.arange(nt) < nu
    rows = []
    for r, (si, lay, d_, sel, mv) in enumerate(jobs):
        s = sets[si]
        held = np.setdiff1d(good, sel)
        rec = dict(setting=si, file=s["file"], alpha=s["alpha"], alpha_free=s["alpha_f"], re=s["re"], layout=lay, draw=d_,
                   taps_given=len(sel), taps_held=len(held), placement_move=mv, spread=float(spread[r]),
                   fit_alpha=float(fitn[r]), cn_net=float(cn_net[r]), cm_net=float(cm_net[r]))
        meas = s["cpf"]
        if len(held):
            w = np.zeros(nt)
            for surf in (is_up, ~is_up):
                h_ = held[surf[held]]
                w[h_] = cell_weights(xs[h_])
            curves = [("net", pred[r]), ("start", start[r])]
            if do_ncrit and tables:
                key = (float(np.round(s["re"] / NCRIT_RE_ROUND) * NCRIT_RE_ROUND), 9.0)
                if key in tables and len(tables[key][0]):
                    gu, gl = sel[is_up[sel]], sel[~is_up[sel]]
                    c9, _ = xfoil_fit(tables[key][0], tables[key][1], xg, xs[gu], meas[gu], xs[gl], meas[gl], s["alpha_f"], arc=arc)
                    curves.append(("xfoil9fit", c9))
            for m_, c_ in curves:
                if c_ is None:
                    rec[f"rmsew_{m_}"] = np.nan
                    continue
                pu, pl = read(c_)
                e2 = (np.r_[pu, pl] - meas) ** 2
                rec[f"rmsew_{m_}"] = float(np.sqrt((w[held] * e2[held]).sum() / w[held].sum()))
                rec[f"rmse_{m_}"] = float(np.sqrt(e2[held].mean()))
        rows.append(rec)
    res = pd.DataFrame(rows)
    res["band_sim"] = calib * res.spread
    if rb is not None:
        res["band_real"] = band_of(res.spread.to_numpy(), rb[0], rb[1], rb[2])
    out_l = TUNNEL_DIR / f"{stem}_layouts.csv"
    res.to_csv(out_l, index=False)
    # ---- tables
    rms = lambda v: float(np.sqrt(np.nanmean(np.square(v)))) if pd.Series(v).notna().any() else np.nan
    sc = res[res.layout != "all taps"].dropna(subset=["rmsew_net"])
    mcols = [c for c in ("rmsew_net", "rmsew_start", "rmsew_xfoil9fit") if c in sc]
    names_m = {"rmsew_net": "network", "rmsew_start": "physics start", "rmsew_xfoil9fit": "XFOIL Ncrit 9, fitted angle"}
    tab = []
    for k, g in sc[sc.layout == "random"].groupby("taps_given"):
        row = {"taps given": k, "settings": g.setting.nunique()}
        for c in mcols:
            row[names_m[c]] = rms(g[c])
        lo_, hi_ = boot_ci(g.setting, g.rmsew_net ** 2)
        row["network 95% CI"] = f"{lo_:.4f}-{hi_:.4f}"
        for t in TUNNEL_TARGETS:
            row[f"share <= {t:g}"] = float((g.rmsew_net <= t).mean())
        pl_ = sc[(sc.layout == "model placement") & (sc.taps_given == k)]
        row["model placement"] = rms(pl_.rmsew_net) if len(pl_) else np.nan
        tab.append(row)
    tab = pd.DataFrame(tab).set_index("taps given")
    print(f"\n=== WITHHELD TAPS on {foil.name}: chord-weighted Cp RMSE of the taps NOT given, RMS over settings "
          f"(random layouts, {TUNNEL_DRAWS} per setting; 95% interval resamples settings; free-air, incompressible-equivalent) ===\n"
          + tab.round(4).to_string())
    for t in TUNNEL_TARGETS:
        ok_ = tab.index[tab[f"share <= {t:g}"] >= 0.9]
        print(f"  Cp chord <= {t:g}: 90% of random layouts meet it from {ok_.min() if len(ok_) else 'none of the'} taps")
    if "model placement" in tab and tab["model placement"].notna().any():
        pp = sc[sc.layout == "model placement"].groupby(["setting", "taps_given"]).rmsew_net.first()
        rr = sc[sc.layout == "random"].groupby(["setting", "taps_given"]).rmsew_net.apply(lambda v: float(np.sqrt(np.mean(v ** 2))))
        both = pd.concat({"placed": pp, "random": rr}, axis=1).dropna()
        better = (both.placed < both.random).mean()
        print(f"  model placement (mapped to the existing taps, mean move {np.nanmean(sc.placement_move) * chord_mm:.1f} mm) beats "
              f"the RMS of random layouts in {better:.0%} of {len(both)} (setting, tap count) pairs")
    print("\n=== ERROR BANDS on this foil: share of layouts whose error is inside the band (95% interval resamples settings) ===")
    for b_ in [c for c in ("band_sim", "band_real") if c in sc]:
        for (a_, b2) in COV_TAP_BANDS:
            g = sc[(sc.taps_given >= a_) & (sc.taps_given <= b2)]
            if len(g):
                cv = g.rmsew_net <= g[b_]
                lo_, hi_ = cluster_boot_cover(g.setting, cv)
                print(f"  {'simulated band' if b_ == 'band_sim' else 'real-air band':15s} {a_:>2d}-{b2:<2d} taps: {cv.mean():6.1%} "
                      f"[{lo_:5.1%}, {hi_:5.1%}]  ({len(g)} layouts)")
    # ---- forces: taps + twin, balance, network (all taps); normal force and moment, free air
    al = res[res.layout == "all taps"].set_index("setting")
    ft = []
    for si, s in enumerate(sets):
        a_ = np.radians(s["alpha_f"])
        cn_of = lambda l_: float(l_[0] * np.cos(a_) + l_[1] * np.sin(a_))
        ft.append({"setting": si, "alpha free air": s["alpha_f"], "CN taps+twin": cn_of(s["free_loads"]),
                   "CN balance": cn_of(s["free_bal"]) if s["free_bal"] is not None else np.nan,
                   "CN network": float(al.loc[si, "cn_net"]) if si in al.index else np.nan,
                   "CM taps+twin": float(s["free_loads"][2]),
                   "CM balance": float(s["free_bal"][2]) if s["free_bal"] is not None else np.nan,
                   "CM network": float(al.loc[si, "cm_net"]) if si in al.index else np.nan,
                   "network alpha offset": float(al.loc[si, "fit_alpha"]) - s["alpha_f"] if si in al.index else np.nan})
    ft = pd.DataFrame(ft).set_index("setting")
    print("\n=== FORCES, free air (taps+twin = the twin's integration; network = its curve from all good taps; CN = CL cos a + CD sin a) ===\n"
          + ft.round(4).to_string())
    if ft["CN balance"].notna().any():
        for c in ("CN taps+twin", "CN network"):
            print(f"  {c} minus balance: RMS {rms(ft[c] - ft['CN balance']):.4f}, mean {np.nanmean(ft[c] - ft['CN balance']):+.4f}")
        for c in ("CM taps+twin", "CM network"):
            print(f"  {c} minus balance: RMS {rms(ft[c] - ft['CM balance']):.4f}, mean {np.nanmean(ft[c] - ft['CM balance']):+.4f}")
    else:
        print("  no balance values in the recordings: forces from the taps only")
    if fit is not None and fit.get("ok"):
        print(f"  network's own angle offset (fitted ideal-flow angle minus free-air angle), median {np.nanmedian(ft['network alpha offset']):+.2f} deg; "
              f"XFOIL fit alpha0 {fit['a0_best']:+.2f} deg (the network's is an IDEAL-flow angle: expected larger)")
    out_s = TUNNEL_DIR / f"{stem}_settings.csv"
    st_tab.join(ft.reset_index(drop=True).drop(columns=["alpha free air"])).to_csv(out_s, index=False)
    # ---- plots: tap-count curve, Ncrit fit, Cp at up to 4 settings
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3 if fit and fit.get("ok") else 2, figsize=(15 if fit and fit.get("ok") else 10, 4.2))
        for c in mcols:
            ax[0].plot(tab.index, tab[names_m[c]], marker="o", ms=3, label=names_m[c])
        if "model placement" in tab and tab["model placement"].notna().any():
            ax[0].plot(tab.index, tab["model placement"], marker="s", ms=3, label="network, model placement")
        for t in TUNNEL_TARGETS:
            ax[0].axhline(t, color="0.7", lw=0.8, ls="--")
        ax[0].set_xlabel("taps given")
        ax[0].set_ylabel("chord-weighted Cp RMSE, withheld taps")
        ax[0].set_yscale("log")
        ax[0].legend(fontsize=7)
        ax[0].set_title(f"{foil.name}: error vs number of taps", fontsize=9)
        si = int(np.argmin([abs(s["alpha_f"] - 4.0) for s in sets]))
        s = sets[si]
        r8 = res[(res.setting == si) & (res.layout == "random") & (res.taps_given == 8)]
        ax[1].plot(xu, s["cpf"][:nu], "ko", ms=4, label="measured (free air)")
        ax[1].plot(xl, s["cpf"][nu:], "ko", ms=4, mfc="none")
        if len(r8):
            rr_ = int(r8.index[0])
            ax[1].plot(xg, pred[rr_][:NX], color="C0", lw=1.2, label="network, 8 taps given")
            ax[1].plot(xg, pred[rr_][NX:], color="C0", lw=1.2, ls="--")
            g8 = jobs[rr_][3]
            ax[1].plot(xs[g8], s["cpf"][g8], "o", color="C3", ms=6, mfc="none", label="the 8 given taps")
        ax[1].invert_yaxis()
        ax[1].set_xlabel("x/c")
        ax[1].set_ylabel("Cp")
        ax[1].legend(fontsize=7)
        ax[1].set_title(f"alpha {s['alpha_f']:.1f} deg free air, Re {s['re']:.2e}", fontsize=9)
        if fit and fit.get("ok"):
            ax[2].plot(fit["grid"], np.sqrt(fit["J"]), "o-", ms=4)
            ax[2].axvspan(*fit["ci"], color="C1", alpha=0.2, label="95% interval")
            ax[2].axvline(fit["ncrit"], color="C1", lw=1, label=f"Ncrit {fit['ncrit']:.2f}")
            ax[2].set_xlabel("Ncrit")
            ax[2].set_ylabel("Cp RMS, XFOIL vs taps (best alpha0)")
            ax[2].legend(fontsize=7)
            ax[2].set_title("Ncrit fit", fontsize=9)
        fig.tight_layout()
        png = TUNNEL_DIR / f"{stem}.png"
        fig.savefig(png, dpi=140)
        plt.close(fig)
    except Exception as e:
        png = None
        print(f"[tunnel] plot not made ({type(e).__name__}: {e})")
    print(f"\nsaved in {TUNNEL_DIR}: {out_s.name}, {out_l.name}" + (f", {stem}_ncrit.npz" if do_ncrit else "")
          + (f", {png.name}" if png else "") + f"; total time {time.time() - t0:.0f} s")
    print("NOTE: by the project rule the tunnel foils are a TEST: nothing here trains the network. Ncrit and alpha0 are "
          "calibrations of the XFOIL comparison; Ncrit carries over between foils (a tunnel property), alpha0 does not.")


def selftest(with_xfoil=False):
    xg = 0.5 * (1 - np.cos(np.linspace(0, np.pi, NX)))
    checks = []
    # --- reader, tap snapping, reading curves at taps, CN from taps, XFOIL lookup
    with tempfile.TemporaryDirectory() as td:
        f_ = Path(td) / "a.csv"
        good = [(0, "A", "S", 2.0, 0.05, 2e5, "top", x_, -x_) for x_ in (0.9, 0.5, 0.5, 0.1, 0.0)] + \
               [(0, "A", "S", 2.0, 0.05, 2e5, "bottom", x_, x_) for x_ in (0.05, 0.4, 0.8)]
        flip = [(1, "A", "S", 4.0, 0.05, 2e5, "top", x_, 0.0) for x_ in (0.1, 0.5, 0.9)] + \
               [(1, "A", "S", 4.0, 0.05, 2e5, "bottom", x_, 0.0) for x_ in (0.1, 0.5, 0.9)]
        pd.DataFrame(good + flip, columns=["case", "airfoil", "source", "alpha", "mach", "re", "surface", "x", "cp"]).to_csv(f_, index=False)
        cs_, out_ = aspire_cases(f_)
    amb_rows = pd.DataFrame({"surface": ["top", "top", "top", "top", "top", "bottom", "bottom", "bottom", "bottom"],
                             "x": [0.30, 0.05, 0.02, 0.0, 0.0001, 0.0, 0.0001, 0.02, 0.30],
                             "cp": [-0.5, -0.9, 0.9, -0.7, -0.87, -0.7, 0.21, 0.9, 0.1]})
    am4, amm = ambiguous_points(amb_rows, 4.0), ambiguous_points(amb_rows, -4.0)
    checks.append(("surface-ambiguous points: at +4 deg the upper Cp 0.9 at x 0.02 and the leading-edge point written on both "
                   "surfaces (same Cp) are caught; two different taps at the same x (Cp -0.87 and +0.21) and the lower Cp 0.9 "
                   "are kept; at -4 deg the mirror",
                   bool(am4.tolist() == [False, False, True, True, False, True, False, False, False] and
                        amm.tolist() == [False, False, False, True, False, True, False, True, False])))
    checks.append(("aspire reader: a case in file order is read (same-x taps averaged, x ascending), a case with the upper "
                   "surface in the wrong order is left out with its reason",
                   len(cs_) == 1 and cs_[0]["merged"] == 1 and np.allclose(cs_[0]["x_up"], [0, 0.1, 0.5, 0.9]) and
                   np.allclose(cs_[0]["cp_up"], [0, -0.1, -0.5, -0.9]) and list(out_.case) == [1] and "order" in out_.reason.iloc[0]))
    jg, dg, ug = aspire_snap(xg[[3, 10, 10, 20]] + np.array([0, 0, 1e-4, 0]), False, xg)
    checks.append(("aspire: taps on stored points snap there with no distance; of two taps on one point only the nearer is "
                   "a network input", bool(np.array_equal(jg, NX + np.array([3, 10, 10, 20])) and dg[[0, 1, 3]].max() < 1e-12
                                            and ug.tolist() == [True, True, False, True])))
    j0, _, _ = aspire_snap(np.array([0.0, 1.0]), True, xg)
    checks.append(("aspire: taps at the leading and trailing edge snap to the nearest CANDIDATE point",
                   bool(np.isin(j0, CAND).all() and j0.tolist() == [1, NX - 2])))
    crv = np.r_[np.sin(3 * xg), np.cos(2 * xg)]
    pu_, pl_ = curve_at(crv, xg, xg[5:9], xg[30:33])
    cn_flat = taps_cn(np.array([0.0, 0.3, 1.0]), np.zeros(3), np.array([0.0, 0.6, 1.0]), np.ones(3))
    checks.append(("aspire: a curve read at its own points returns those values; uniform loading over taps 0..1 gives CN = 1",
                   bool(np.allclose(pu_, crv[5:9]) and np.allclose(pl_, crv[NX + 30:NX + 33]) and abs(cn_flat - 1) < 1e-12)))
    zc_ = np.array([[1.0] * 100, [3.0] * 100, [10.0] * 100])
    xc_, ru_ = aspire_xfoil(np.array(["a", "a", "a"]), np.array([1e5, 1e5, 3e5]), np.array([2.0, 3.0, 2.0]), zc_, "a", 1.4e5, 2.5)
    checks.append(("aspire: XFOIL lookup takes the nearest Re (log) and interpolates between angles",
                   bool(ru_ == 1e5 and np.allclose(xc_, 2.0))))
    # --- added 01 Dec 2026: chord weights, layouts on both surfaces, XFOIL angle fit, scatter, recalibrated band, bootstrap
    w4 = cell_weights(np.array([0.1, 0.3, 0.5, 0.9]))
    checks.append(("chord weights: each tap gets the stretch between the midpoints to its neighbours (ends at x = 0 and 1), "
                   "summing to 1; a single tap gets the whole surface",
                   bool(np.allclose(w4, [0.2, 0.2, 0.3, 0.3]) and np.allclose(cell_weights(np.array([0.4])), [1.0]))))
    rg = np.random.default_rng(3)
    lays_ = [surface_layout(rg, np.arange(22), 22 + np.arange(11), 16) for _ in range(200)]
    checks.append(("layouts: 16 of 22 + 11 taps, always 16 different taps with at least 6 on EACH surface; too few usable "
                   "taps -> no layout; 1 tap -> exactly 1; 2 taps -> one on each surface",
                   all(len(set(l_)) == 16 and (l_ < 22).sum() >= 6 and (l_ >= 22).sum() >= 6 for l_ in lays_) and
                   surface_layout(rg, np.arange(3), 3 + np.arange(2), 8) is None and
                   all(len(surface_layout(rg, np.arange(22), 22 + np.arange(11), 1)) == 1 for _ in range(50)) and
                   all(sorted(surface_layout(rg, np.arange(22), 22 + np.arange(11), 2) >= 22) == [False, True] for _ in range(50))))
    als = np.arange(-4.0, 12.01, 0.5)
    crvs = np.array([np.r_[-0.1 * a_ * (1 - xg), 0.05 * a_ * (1 - xg)] for a_ in als])
    tx = np.array([0.1, 0.4, 0.7])
    cf_, af_ = xfoil_fit(als, crvs, xg, tx, -0.1 * 6.5 * (1 - tx), tx, 0.05 * 6.5 * (1 - tx), 2.0)
    cn_, an_ = xfoil_fit(als, crvs, xg, tx, -0.1 * 6.5 * (1 - tx), tx, 0.05 * 6.5 * (1 - tx), 2.0, span=3.0)
    checks.append(("XFOIL angle fit: finds the stored curve that matches the taps (6.5 deg, given 2 deg) and searches "
                   "only within the span", bool(af_ == 6.5 and np.allclose(cf_, crvs[als == 6.5][0]) and an_ == 5.0)))
    xs_ = np.linspace(0.1, 0.95, 400)
    noise_ = 0.05 * np.random.default_rng(4).standard_normal(400)
    s_est, n_used = tap_scatter(xs_, 0.3 * xs_ ** 2 - 0.5 + noise_)
    checks.append((f"scatter: a smooth curve plus noise 0.05 gives an estimate of {s_est:.3f} (within 15%); taps below "
                   f"x/c {ASPIRE_SCATTER_X:g} are not used", bool(abs(s_est - 0.05) < 0.0075 and n_used == 398 and
                                                                  tap_scatter(np.array([0.01, 0.02, 0.03, 0.05, 0.08, 0.2]),
                                                                              np.zeros(6))[1] == 0)))
    rb = np.random.default_rng(5)
    spr = rb.uniform(0.01, 0.05, 4000)
    err = np.abs(rb.standard_normal(4000)) * np.sqrt((2.0 * spr) ** 2 + 0.08 ** 2)
    hold = {}
    for f_ in ("scale", "floor"):
        p_ = band_fit(err[:2000], spr[:2000], f_, 2.0)
        hold[f_] = float((err[2000:] <= band_of(spr[2000:], f_, p_, 2.0)).mean())
    checks.append((f"error band: both forms fitted on half of made-up errors hold about 90% on the other half (scale "
                   f"{hold['scale']:.3f}, floor {hold['floor']:.3f}); the conformal quantile is right",
                   bool(all(abs(v - 0.90) < 0.03 for v in hold.values()) and conformal_q(np.arange(1, 11), 0.9) == 10
                        and conformal_q(np.arange(1, 20), 0.9) == 18)))
    sc_ = np.r_[np.full(900, 0.1), np.linspace(1, 2, 100)]                       # airfoil A: 900 rows, B: 100 rows
    wq = conformal_q(sc_, 0.9, np.r_[np.full(900, 1 / 900), np.full(100, 1 / 100)])
    checks.append((f"error band, airfoils weighted equally: a large data set no longer sets the band alone (weighted "
                   f"90% point {wq:.2f}, unweighted {conformal_q(sc_, 0.9):.2f})", bool(abs(wq - 1.8) < 0.02 and conformal_q(sc_, 0.9) < 1.05)))
    # --- added 01 Dec 2026 (stage 1): reading curves along the surface, data check
    th = np.linspace(0, np.pi, 160)
    xc = 0.5 * (1 - np.cos(th))
    yt = 0.6 * (0.2969 * np.sqrt(xc) - 0.126 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1015 * xc ** 4)   # NACA 0012
    arc_ = arc_maps(np.r_[xc[::-1], xc[1:]], np.r_[yt[::-1], -yt[1:]])
    dense = np.linspace(0, 1, 200001)
    yd = 0.6 * (0.2969 * np.sqrt(dense) - 0.126 * dense - 0.3516 * dense ** 2 + 0.2843 * dense ** 3 - 0.1015 * dense ** 4)
    s_true = np.r_[0, np.cumsum(np.hypot(np.diff(dense), np.diff(yd)))]
    s_grid = np.interp(xg, dense, s_true)
    crv_s = np.r_[s_grid, s_grid]                                    # a 'Cp' equal to the distance along the surface
    xt_ = 0.5 * (xg[1:5] + xg[2:6])                                   # taps half-way between grid points at the nose
    want = np.interp(xt_, dense, s_true)
    e_arc = np.abs(curve_at(crv_s, xg, xt_, xt_, arc_)[0] - want).max()
    e_x = np.abs(curve_at(crv_s, xg, xt_, xt_)[0] - want).max()
    checks.append((f"reading along the surface: on NACA 0012 a curve that is linear in surface distance is read at nose "
                   f"taps with error {e_arc:.1e} (in x: {e_x:.1e}); the upper-surface length matches the exact one",
                   bool(e_arc < 0.1 * e_x and abs(arc_[0][1][-1] - s_true[-1]) < 0.002 * s_true[-1])))
    xu_t = np.linspace(0.02, 0.95, 20)
    good_ = upper_sucks_share(xu_t, -0.5 * np.ones(20), xu_t, 0.2 * np.ones(20))
    swap_ = upper_sucks_share(xu_t, 0.2 * np.ones(20), xu_t, -0.5 * np.ones(20))
    checks.append(("data check: upper surface sucking more gives share 1; swapped surfaces give 0",
                   bool(good_ == 1.0 and swap_ == 0.0)))
    u2 = rb.uniform(0, 2, 300) ** 2                                   # squared errors of 300 made-up cases, 3 rows each
    lo_b, hi_b = boot_ci(np.repeat(np.arange(300), 3), np.repeat(u2, 3))
    checks.append((f"bootstrap: the 95% interval ({lo_b:.3f} to {hi_b:.3f}) contains the RMS of the data ({np.sqrt(u2.mean()):.3f}) "
                   "and is narrow for 300 cases", bool(lo_b < np.sqrt(u2.mean()) < hi_b and hi_b - lo_b < 0.15)))
    # coverage check: cluster bootstrap and the airfoil-level conformal band
    g_ = np.repeat(np.arange(40), 25)
    c_cl = np.repeat(rb.random(40) < 0.9, 25)                         # whole airfoils covered or not (fully correlated rows)
    lo_c, hi_c = cluster_boot_cover(g_, c_cl)
    lo_r, hi_r = cluster_boot_cover(np.arange(1000), c_cl)            # the same rows taken as independent
    checks.append((f"coverage interval resamples whole airfoils: {lo_c:.3f}-{hi_c:.3f} contains the share {c_cl.mean():.3f} and is "
                   f"wider than treating the 1000 rows as independent ({lo_r:.3f}-{hi_r:.3f})",
                   bool(lo_c <= c_cl.mean() <= hi_c and (hi_c - lo_c) > 2 * (hi_r - lo_r))))
    sc6 = [np.full(10, v) for v in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)]
    sc19 = [np.full(10, float(v)) for v in range(1, 20)]
    f6, w6, nmin = airfoil_conformal(sc6, 0.9)
    f19, _, _ = airfoil_conformal(sc19, 0.9)
    checks.append((f"small-sample band: 6 airfoils give no finite 90% band (worst airfoil {w6:g}), at least {nmin} are needed; "
                   f"19 airfoils give the 18th smallest ({f19:g})", bool(np.isinf(f6) and w6 == 6.0 and nmin == 9 and f19 == 18.0)))
    # tunnel test: recording reader, settings, placement mapping, Ncrit fit on made-up XFOIL tables
    tw_ = _twin(CHORD_MM)
    with tempfile.TemporaryDirectory() as td:
        xu_, xl_ = np.array([0.05, 0.2, 0.5, 0.8]), np.array([0.1, 0.4, 0.7])
        head = ("#x_upper," + ",".join(f"{v:.5f}" for v in xu_) + "\n#x_lower," + ",".join(f"{v:.5f}" for v in xl_) + "\n" +
                ",".join(["t_s", "frame", "alpha_deg", "speed_ms", "q_pa", "q_source", "settled", "CL", "CD", "Cm"]
                         + [f"Cp_U{i + 1}" for i in range(4)] + [f"Cp_L{i + 1}" for i in range(3)]) + "\n")
        lines, k_ = [], 0
        for a_, n_, settled_ in ((4.0, 8, 1), (4.0, 3, 0), (8.0, 6, 1), (8.02, 3, 1)):
            for i in range(n_):
                cp_ = [-0.5 - 0.1 * a_, -0.4, -0.2, 0.0, 0.2, 0.1, 0.05]
                cp_ = [c + 0.01 * ((i % 2) * 2 - 1) for c in cp_]
                lines.append(",".join(str(v) for v in [k_ * 0.1, k_, a_, 20.0, 240.0, "tube", settled_, 0.5, 0.02, -0.05] + cp_))
                k_ += 1
        fp = Path(td) / "run.csv"
        fp.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
        tw_.seal_recording(str(fp), len(lines))
        rec_ = read_recording(fp, tw_)
        sets_, short_ = group_settings(rec_)
        ok_rd = (rec_["seal"] == "verified" and rec_["n_unsettled"] == 3 and len(sets_) == 2 and sets_[0]["frames"] == 8
                 and sets_[1]["frames"] == 9 and abs(sets_[0]["cp"][0] - (-0.9)) < 1e-12 and abs(sets_[0]["cp_sd"][1] - 0.010690) < 1e-5
                 and short_ == [])
        fp.write_text(fp.read_text(encoding="utf-8").replace(",20.0,", ",21.0,", 1), encoding="utf-8")
        try:
            read_recording(fp, tw_)
            refused = False
        except SystemExit:
            refused = True
    checks.append(("tunnel recording: seal verified, unsettled frames left out, consecutive frames grouped into 2 settings "
                   "(8.00 and 8.02 deg are one), means and scatter right; a changed file is REFUSED", bool(ok_rd and refused)))
    sel_, mv_ = placement_from_ranking([0.21, 0.09, 0.51, 0.06], [1, 0, 1, 1], xu_, xl_, np.arange(7), 3)
    checks.append(("model placement: ranked positions take the nearest unused existing tap on their surface (0.21 -> U 0.2, "
                   "0.09 -> L 0.1, 0.51 -> U 0.5)", bool(sel_ is not None and list(sel_) == [1, 2, 4] and abs(mv_ - 0.01) < 1e-9)))
    xg_ = xg.astype(np.float64)
    base = np.r_[-np.sqrt(1 - xg_), np.sqrt(1 - xg_)]                 # a made-up 'Cp' shape on the 100-point grid
    bump = np.r_[np.exp(-((xg_ - 0.5) / 0.1) ** 2), np.zeros(NX)]
    mk = lambda a, n: 0.1 * a * base + 0.02 * n * bump
    al_ = np.round(np.arange(-8.0, 14.01, 0.5), 1)
    tabs = {(2e5, n): (al_, np.array([mk(a, n) for a in al_])) for n in NCRIT_GRID}
    xt = np.linspace(0.05, 0.95, 12)
    rd_ = lambda c, xt=xt: (np.interp(xt, xg_, c[:NX]), np.interp(xt, xg_, c[NX:]))
    wt = np.r_[cell_weights(xt), cell_weights(xt)] / 2
    meas_ = []
    for a in (0.0, 2.0, 4.0, 6.0, 8.0):
        cu_, cl__ = rd_(mk(a + 0.7, 4.4))
        meas_.append(dict(re=2e5, alpha=a, cpu=cu_, cpl=cl__, w=wt, read=rd_))
    f_ = ncrit_fit(tabs, meas_, n_boot=50)
    tabs_flat = {(2e5, n): (al_, np.array([0.1 * a * base for a in al_])) for n in NCRIT_GRID}
    for m_ in meas_:
        m_["cpu"], m_["cpl"] = rd_(0.1 * (m_["alpha"] + 0.7) * base)
    f_flat = ncrit_fit(tabs_flat, meas_, n_boot=20)
    checks.append((f"Ncrit fit on made-up tables: Ncrit 4.4 and alpha0 0.7 recovered ({f_['ncrit']:.2f}, {f_['a0_best']:+.2f}); "
                   "a curve that does not depend on Ncrit is reported NOT IDENTIFIABLE",
                   bool(f_["ok"] and abs(f_["ncrit"] - 4.4) < 0.25 and abs(f_["a0_best"] - 0.7) < 0.06 and not f_["flat"] and f_flat["flat"])))
    if with_xfoil:
        import xfoil_core as xc
        shp = Path("data/airfoils_uiuc/naca4412.dat")
        jobs_ = [(str(shp), 2e5, n, -6.0, 12.0) for n in (3.0, 4.0, 5.0, 9.0)]
        tabs_x = {}
        for j_ in jobs_:
            r_, n_, al2, cv2, _ = _xfoil_job(j_)
            tabs_x[(r_, n_)] = (al2, cv2)
        xt2 = np.r_[0.02, np.linspace(0.05, 0.95, 14)]
        rd2 = lambda c: (np.interp(xt2, xc.XG, c[:NX]), np.interp(xt2, xc.XG, c[NX:]))
        w2 = np.r_[cell_weights(xt2), cell_weights(xt2)] / 2
        mx = []
        for a in (0.0, 2.0, 4.0, 6.0):
            c_ = table_at(*tabs_x[(2e5, 4.0)], a + 0.5)
            if c_ is not None:
                cu2, cl2 = rd2(c_)
                mx.append(dict(re=2e5, alpha=a, cpu=cu2, cpl=cl2, w=w2, read=rd2))
        fx = ncrit_fit(tabs_x, mx, grid=(3.0, 4.0, 5.0, 9.0), n_boot=20) if len(mx) >= 3 else {"ok": False}
        checks.append((f"Ncrit fit with REAL XFOIL (NACA 4412, Re 2e5, taps made at Ncrit 4 and alpha0 0.5; {len(mx)} angles): "
                       + (f"Ncrit {fx['ncrit']:.2f}, alpha0 {fx['a0_best']:+.2f}" if fx.get("ok") else "XFOIL did not converge"),
                       bool(fx.get("ok") and abs(fx["ncrit"] - 4.0) < 0.5 and abs(fx["a0_best"] - 0.5) < 0.1)))
    print("=== SELF-TEST (aspire_test.py) ===")
    for text, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    if not all(ok for _, ok in checks):
        raise SystemExit("A self-test FAILED.")


# ================================================================ PAPER FIGURES (--paper-figs): graphs from saved results
PAPER_DIR = Path("data/ml_out/paper_figs")
FIG_SPLITS = ["test", "test_uiuc", "test_thick", "test_camber"]
FIG_SPLIT_LABEL = {"test": "test (generated)", "test_uiuc": "test_uiuc (real UIUC)", "test_thick": "test_thick (thicker)",
                   "test_camber": "test_camber (more camber)"}
FIG_METHODS = [("network", "physics + network (ours)", "#257de0", "-", "o"), ("ridge", "ridge", "#f47230", "--", "s"),
               ("gappy_pod", "gappy POD", "#00b894", "-.", "^"), ("physics_start", "physics start curve", "#9c9c9c", ":", "v")]
FIG_SPLIT_COLOR = {"test": "#257de0", "test_uiuc": "#f47230", "test_thick": "#00b894", "test_camber": "#6a4ce2"}
FIG_BOOT = 1000                                     # bootstrap resamples of whole airfoils for the 95% intervals


def _fig_style(plt):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def pooled_rmse(d, col="cpw_mse"):
    """Error over many airfoils as ml_cohort.py reports it: root of the mean squared error over all rows (each airfoil's
    mean square weighted by its number of rows n). Gives 0.0214 for the network on test at 16 predicted taps."""
    return float(np.sqrt((d[col] * d.n).sum() / d.n.sum())) if len(d) else np.nan


def fig_boot_ci(d, col="cpw_mse", seed=0):
    """95% interval of pooled_rmse, resampling WHOLE airfoils (one row per airfoil in d)."""
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    v, n = d[col].to_numpy(), d.n.to_numpy()
    idx = rng.integers(0, len(d), (FIG_BOOT, len(d)))
    r = np.sqrt((v[idx] * n[idx]).sum(1) / n[idx].sum(1))
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def run_paper_figs(scheme="logical", version=NET_VERSION):
    """Publication graphs of the ML results from the SAVED result files (nothing trained, no XFOIL). Every graph is
    written as PDF (for LaTeX) and PNG, with a CSV of exactly the numbers drawn."""
    t0 = time.time()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        raise SystemExit(f"matplotlib is needed for --paper-figs ({e})")
    _fig_style(plt)
    tag = f"{scheme}{NET_FILES[version]}"
    files = {"methods": PLACE_DIR / f"placement_net_methods_{tag}_rescore.csv",
             "results": PLACE_DIR / f"placement_net_results_{tag}_rescore.csv",
             "coverage": PLACE_DIR / f"coverage_{tag}.csv", "aspire": PLACE_DIR / f"aspire_test_{tag}.csv",
             "splits": Path("data/ml_splits.csv")}
    for k in ("methods", "results"):                # fall back to the training run's files when no rescore exists
        if not files[k].exists():
            files[k] = Path(str(files[k]).replace("_rescore", ""))
    print(f"=== paper figures from saved results (networks {version}, split '{scheme}'); nothing is trained ===")
    data = {}
    for k, f in files.items():
        if f.exists():
            data[k] = pd.read_csv(f)
            print(f"  reads {f} (saved {time.strftime('%Y-%m-%d %H:%M', time.localtime(f.stat().st_mtime))}, {len(data[k])} rows)")
        else:
            print(f"  MISSING {f}: the graphs that need it are skipped")
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    made, skipped = [], []

    def save(fig, name, table):
        fig.savefig(PAPER_DIR / f"{name}.pdf")
        fig.savefig(PAPER_DIR / f"{name}.png", dpi=200)
        plt.close(fig)
        pd.DataFrame(table).to_csv(PAPER_DIR / f"{name}_data.csv", index=False)
        made.append(name)

    m = data.get("methods")
    r = data.get("results")
    # ---- 1. error against number of taps, all methods, predicted layouts
    if m is not None:
        fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.3), sharey=True)
        rows = []
        for ax, s in zip(axs, FIG_SPLITS):
            d = m[(m.split == s) & (m.layout == "predicted")]
            for meth, lab, col, ls, mk in FIG_METHODS:
                dd = d[d.method == meth]
                ks = sorted(dd.taps.unique())
                e = [pooled_rmse(dd[dd.taps == k]) for k in ks]
                ax.plot(ks, e, color=col, ls=ls, marker=mk, ms=2.5, markevery=4, label=lab)
                rows += [{"split": s, "method": meth, "taps": k, "rmse_cpw": v, "airfoils": int((dd.taps == k).sum())}
                         for k, v in zip(ks, e)]
            ax.axhline(0.05, color="#191919", lw=0.6, ls=(0, (1, 2)))
            ax.set_yscale("log")
            ax.set_title(FIG_SPLIT_LABEL[s], loc="left")
            ax.set_xlabel("number of taps")
            ax.grid(alpha=0.25, lw=0.4, which="both")
        axs[0].set_ylabel("chord-weighted $C_p$ RMSE")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.1))
        save(fig, "fig_ml_taps", rows)
    else:
        skipped.append("fig_ml_taps")
    # ---- 2. methods at 8 and 16 taps with 95% intervals over airfoils
    if m is not None:
        fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
        rows, w = [], 0.2
        for ax, k in zip(axs, (8, 16)):
            for j, (meth, lab, col, ls, mk) in enumerate(FIG_METHODS):
                vals, los, his = [], [], []
                for s in FIG_SPLITS:
                    dd = m[(m.split == s) & (m.layout == "predicted") & (m.method == meth) & (m.taps == k)]
                    v, (lo, hi) = pooled_rmse(dd), fig_boot_ci(dd, seed=k)
                    vals.append(v); los.append(v - lo); his.append(hi - v)
                    rows.append({"taps": k, "split": s, "method": meth, "rmse_cpw": v, "ci95_low": lo, "ci95_high": hi,
                                 "airfoils": len(dd)})
                x = np.arange(len(FIG_SPLITS)) + (j - 1.5) * w
                ax.bar(x, vals, w * 0.92, color=col, label=lab, yerr=[los, his], error_kw={"lw": 0.7, "capsize": 1.5})
            ax.set_yscale("log")
            ax.set_xticks(np.arange(len(FIG_SPLITS)), FIG_SPLITS)
            ax.set_title(f"{k} taps (predicted positions)", loc="left")
            ax.grid(axis="y", alpha=0.25, lw=0.4, which="both")
        axs[0].set_ylabel("chord-weighted $C_p$ RMSE")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
        save(fig, "fig_ml_methods", rows)
    else:
        skipped.append("fig_ml_methods")
    # ---- 3. spread over airfoils (network, 16 predicted taps)
    if r is not None:
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        rows, box = [], []
        for s in FIG_SPLITS:
            e = np.sqrt(r[(r.split == s) & (r.layout == "predicted") & (r.taps == 16)].cpw_mse.to_numpy())
            box.append(e)
            q = np.percentile(e, [5, 25, 50, 75, 95]) if len(e) else [np.nan] * 5
            rows.append({"split": s, "airfoils": len(e), "p5": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4],
                         "max": float(e.max()) if len(e) else np.nan})
        bp = ax.boxplot(box, whis=(5, 95), showfliers=True, patch_artist=True, widths=0.55,
                        flierprops={"marker": ".", "ms": 2, "mfc": "#666666", "mec": "none"},
                        medianprops={"color": "#191919", "lw": 1})
        for p_, s in zip(bp["boxes"], FIG_SPLITS):
            p_.set_facecolor(FIG_SPLIT_COLOR[s]); p_.set_alpha(0.55)
        ax.set_xticks(range(1, 5), FIG_SPLITS, rotation=15)
        ax.set_yscale("log")
        ax.axhline(0.05, color="#191919", lw=0.6, ls=(0, (1, 2)))
        ax.set_ylabel("$e_c$ per airfoil (16 taps)")
        ax.set_title("network, per airfoil; whiskers 5-95 %", loc="left")
        ax.grid(axis="y", alpha=0.25, lw=0.4, which="both")
        save(fig, "fig_ml_spread", rows)
    else:
        skipped.append("fig_ml_spread")
    # ---- 4. error against shape (thickness, camber)
    if r is not None and "splits" in data:
        sp = data["splits"].set_index("airfoil")
        d = r[(r.layout == "predicted") & (r.taps == 16) & r.split.isin(FIG_SPLITS)].copy()
        d["e"] = np.sqrt(d.cpw_mse)
        d = d.join(sp[["thickness", "camber", "family"]], on="airfoil")
        miss = int(d.thickness.isna().sum())
        if miss:
            print(f"  fig_ml_shape: {miss} airfoils have no thickness/camber in ml_splits.csv and are not drawn")
        d = d.dropna(subset=["thickness", "camber"])
        fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)
        for ax, col, lab in ((axs[0], "thickness", "thickness / chord"), (axs[1], "camber", "camber / chord")):
            for s in FIG_SPLITS:
                dd = d[d.split == s]
                ax.scatter(dd[col], dd.e, s=5, color=FIG_SPLIT_COLOR[s], alpha=0.6, lw=0, label=f"{s} ({len(dd)})")
            ax.set_xlabel(lab); ax.set_yscale("log"); ax.grid(alpha=0.25, lw=0.4, which="both")
        axs[0].set_ylabel("$e_c$ per airfoil (16 taps)")
        axs[1].legend(frameon=False, markerscale=2.5, loc="upper right")
        save(fig, "fig_ml_shape", d[["airfoil", "split", "family", "thickness", "camber", "e"]].rename(columns={"e": "e_c"}))
    else:
        skipped.append("fig_ml_shape")
    # ---- 5. value of placement: layouts at the tap counts where all of them were scored
    if r is not None:
        lays = [("predicted", "predicted (ours)", "#257de0"), ("uniform", "uniform", "#f47230"), ("qr", "QR pivoting", "#00b894"),
                ("global_best", "one global layout", "#6a4ce2"), ("predicted_free", "predicted, no hardware limits", "#9c9c9c")]
        fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.3), sharey=True)
        rows, w = [], 0.16
        for ax, s in zip(axs, FIG_SPLITS):
            d = r[r.split == s]
            ks = sorted(set(d[d.layout == "uniform"].taps))
            for j, (lay, lab, col) in enumerate(lays):
                v = [pooled_rmse(d[(d.layout == lay) & (d.taps == k)]) for k in ks]
                ax.bar(np.arange(len(ks)) + (j - 2) * w, v, w * 0.92, color=col, label=lab)
                rows += [{"split": s, "layout": lay, "taps": k, "rmse_cpw": x_,
                          "airfoils": int(((d.layout == lay) & (d.taps == k)).sum())} for k, x_ in zip(ks, v)]
            ax.set_xticks(range(len(ks)), [str(k) for k in ks]); ax.set_xlabel("number of taps")
            ax.set_title(FIG_SPLIT_LABEL[s], loc="left"); ax.grid(axis="y", alpha=0.25, lw=0.4)
        axs[0].set_ylabel("chord-weighted $C_p$ RMSE (network)")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.08))
        save(fig, "fig_ml_layouts", rows)
    else:
        skipped.append("fig_ml_layouts")
    # ---- 6. loads: CN and CM error against taps
    if m is not None:
        fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4))
        rows = []
        for ax, col, lab in ((axs[0], "cn_mse", "$C_N$ RMSE"), (axs[1], "cm_mse", "$C_M$ RMSE")):
            for s in FIG_SPLITS:
                for meth, ls in (("network", "-"), ("ridge", "--")):
                    d = m[(m.split == s) & (m.layout == "predicted") & (m.method == meth)]
                    ks = sorted(d.taps.unique())
                    v = [pooled_rmse(d[d.taps == k], col) for k in ks]
                    ax.plot(ks, v, color=FIG_SPLIT_COLOR[s], ls=ls, lw=1.1 if meth == "network" else 0.9,
                            label=f"{s}, {'network' if meth == 'network' else 'ridge'}")
                    rows += [{"quantity": col.replace("_mse", ""), "split": s, "method": meth, "taps": k, "rmse": x_}
                             for k, x_ in zip(ks, v)]
            ax.set_yscale("log"); ax.set_xlabel("number of taps"); ax.set_ylabel(lab)
            ax.grid(alpha=0.25, lw=0.4, which="both")
        axs[1].legend(frameon=False, ncol=2, fontsize=6)
        save(fig, "fig_ml_loads", rows)
    else:
        skipped.append("fig_ml_loads")
    # ---- 7. error band: coverage by tap band and reliability curve
    c = data.get("coverage")
    if c is not None:
        fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5))
        rows = []
        bands = ["1-5", "6-10", "11-20", "21-33"]
        tt, w = c[c.table == "sim_split_taps"], 0.2
        for j, s in enumerate(FIG_SPLITS):
            v = [tt[(tt.group == s) & (tt.band == b)] for b in bands]
            y = [float(x.coverage.iloc[0]) * 100 if len(x) else np.nan for x in v]
            lo = [y_ - float(x.ci_low.iloc[0]) * 100 if len(x) else 0 for y_, x in zip(y, v)]
            hi = [float(x.ci_high.iloc[0]) * 100 - y_ if len(x) else 0 for y_, x in zip(y, v)]
            axs[0].bar(np.arange(4) + (j - 1.5) * w, y, w * 0.92, color=FIG_SPLIT_COLOR[s], label=s, yerr=[lo, hi],
                       error_kw={"lw": 0.7, "capsize": 1.5})
            rows += [{"panel": "by taps", "split": s, "band": b, "coverage_pct": y_} for b, y_ in zip(bands, y)]
        axs[0].axhline(90, color="#191919", lw=0.7, ls="--")
        axs[0].set_xticks(range(4), [f"{b} taps" for b in bands]); axs[0].set_ylim(50, 102)
        axs[0].set_ylabel("coverage of the 90 % band (%)")
        fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
        axs[0].grid(axis="y", alpha=0.25, lw=0.4)
        rl = c[c.table == "sim_reliability"]
        for s in FIG_SPLITS:
            d = rl[rl.group == s].sort_values("level")
            axs[1].errorbar(d.level * 100, d.coverage * 100, yerr=[(d.coverage - d.ci_low) * 100, (d.ci_high - d.coverage) * 100],
                            color=FIG_SPLIT_COLOR[s], marker="o", ms=3, lw=1, capsize=1.5, label=s)
            rows += [{"panel": "reliability", "split": s, "nominal_pct": a_ * 100, "coverage_pct": b_ * 100}
                     for a_, b_ in zip(d.level, d.coverage)]
        axs[1].plot([45, 100], [45, 100], color="#191919", lw=0.7, ls=":")
        axs[1].set_xlabel("nominal coverage (%)"); axs[1].set_ylabel("observed coverage (%)")
        axs[1].grid(alpha=0.25, lw=0.4)
        save(fig, "fig_ml_band", rows)
    else:
        skipped.append("fig_ml_band")
    # ---- 8. fitted ideal-flow angle minus true angle (per airfoil mean, 16 taps)
    if r is not None and "fit_minus_true" in r.columns:
        fig, ax = plt.subplots(figsize=(3.5, 2.3))
        rows = []
        bins = np.linspace(-6, 2, 41)
        for s in FIG_SPLITS:
            v = r[(r.split == s) & (r.layout == "predicted") & (r.taps == 16)].fit_minus_true.dropna().to_numpy()
            ax.hist(v, bins=bins, histtype="step", lw=1.1, color=FIG_SPLIT_COLOR[s], density=True, label=s)
            rows.append({"split": s, "airfoils": len(v), "mean_deg": float(v.mean()), "median_deg": float(np.median(v)),
                         "p5_deg": float(np.percentile(v, 5)), "p95_deg": float(np.percentile(v, 95))})
        ax.set_xlabel("fitted minus true angle, per-airfoil mean ($^\\circ$)"); ax.set_ylabel("density")
        ax.legend(frameon=False); ax.grid(alpha=0.25, lw=0.4)
        save(fig, "fig_ml_angle", rows)
    else:
        skipped.append("fig_ml_angle")
    # ---- 9. ASPIRE real air: per airfoil, network against XFOIL (main cases, 16 random taps)
    a = data.get("aspire")
    if a is not None:
        d = a[(a.group == "main") & (a.layout == "random16")]
        need = ["rmsew_net", "rmsew_xfoilfit", "rmsew_xfoil", "rmsew_start"]
        bad = d[need].isna().any(axis=1)
        if bad.any():                               # the same cases for all four curves (as the ASPIRE table in the paper)
            print(f"  fig_ml_aspire: {d[bad].case.nunique()} of {d.case.nunique()} main cases have no XFOIL curve "
                  f"({', '.join(sorted(d[bad].airfoil.unique()))}) and are left out so all four curves compare")
        d = d[~bad]
        curves = [("rmsew_net", "physics + network", "#257de0"), ("rmsew_xfoilfit", "XFOIL, fitted angle", "#00b894"),
                  ("rmsew_xfoil", "XFOIL, stated angle", "#f47230"), ("rmsew_start", "physics start curve", "#9c9c9c")]
        names = sorted(d.airfoil.unique(), key=lambda n: float(np.sqrt((d[d.airfoil == n].rmsew_net ** 2).mean())))
        fig, ax = plt.subplots(figsize=(7.16, 2.5))
        rows, w, rng = [], 0.2, np.random.default_rng(3)
        for j, (col, lab, colr) in enumerate(curves):
            vals, los, his = [], [], []
            for n in names + ["all"]:
                dd = d if n == "all" else d[d.airfoil == n]
                cases = dd.groupby("case")[col].apply(lambda x: float((x ** 2).mean())).to_numpy()
                v = float(np.sqrt(cases.mean()))
                bs = np.sqrt(cases[rng.integers(0, len(cases), (FIG_BOOT, len(cases)))].mean(1))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                vals.append(v); los.append(v - lo); his.append(hi - v)
                rows.append({"airfoil": n, "curve": col, "rmse_cpw": v, "ci95_low": lo, "ci95_high": hi, "cases": len(cases)})
            ax.bar(np.arange(len(names) + 1) + (j - 1.5) * w, vals, w * 0.92, color=colr, label=lab, yerr=[los, his],
                   error_kw={"lw": 0.7, "capsize": 1.5})
        ax.set_xticks(range(len(names) + 1), names + ["all"])
        ax.set_ylabel("$C_p$ RMSE at withheld taps"); ax.legend(frameon=False, ncol=4, loc="upper left")
        ax.set_title("measured pressures (ASPIRE), 16 random taps given; intervals resample cases", loc="left")
        ax.grid(axis="y", alpha=0.25, lw=0.4)
        save(fig, "fig_ml_aspire", rows)
    else:
        skipped.append("fig_ml_aspire")
    print(f"\nsaved in {PAPER_DIR}: " + ", ".join(f"{n}.pdf/.png/_data.csv" for n in made))
    if skipped:
        print("SKIPPED (input file missing): " + ", ".join(skipped))
    print(f"total time {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(description="The trained networks on the ASPIRE measured pressures (withheld taps).")
    ap.add_argument("--scheme", choices=["logical", "random"], default="logical", help="split the networks were trained on")
    ap.add_argument("--net", choices=sorted(NET_FILES), default=NET_VERSION,
                    help=f"which saved networks: v1 (30 Nov 2026), v2 (retrained 01 Dec 2026), v2nc (Ncrit ensemble), "
                         f"v2ft / v2ncft (fine-tuned on ASPIRE, 5 Dec 2026); default {NET_VERSION}")
    ap.add_argument("--selftest", action="store_true", help="check the reader and the tap maths on made-up data and stop")
    ap.add_argument("--coverage", action="store_true", help="coverage check of both error bands from the saved result files")
    ap.add_argument("--tunnel", nargs="+", metavar="RECORDING", help="tunnel test of one foil from wind_tunnel_twin.py recordings")
    ap.add_argument("--foil", metavar="FILE", help="--tunnel: the foil's coordinate file (Selig or Lednicer)")
    ap.add_argument("--chord-mm", type=float, default=CHORD_MM, help="--tunnel: chord of the tunnel model in mm")
    ap.add_argument("--no-ncrit", action="store_true", help="--tunnel: skip the Ncrit fit (no XFOIL run)")
    ap.add_argument("--with-xfoil", action="store_true", help="--selftest: also check the Ncrit fit with real XFOIL")
    ap.add_argument("--paper-figs", action="store_true", help="publication graphs of the ML results from the saved files")
    ap.add_argument("--finetune", action="store_true",
                    help="fine-tune the --net networks on ASPIRE, scored leaving one airfoil out; saves version <net>ft only "
                         "if it is shown to be better")
    ap.add_argument("--ft-steps", type=int, default=FT_STEPS, help=f"--finetune: steps per network (default {FT_STEPS})")
    ap.add_argument("--replay", nargs="+", metavar="FILE",
                    help="--finetune: the Ncrit 9 XFOIL files kept in training (default data\\xfoil_out\\dataset_gen.npz and "
                         "dataset_uiuc.npz)")
    ap.add_argument("--ft-save-anyway", action="store_true",
                    help="--finetune: save the fine-tuned networks even if they are not shown to be better (inspection only)")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a.with_xfoil)
    if a.tunnel:
        if not a.foil:
            raise SystemExit("--tunnel needs --foil FILE (the coordinates of the tested foil)")
        return run_tunnel(a.tunnel, a.foil, a.scheme, a.net, a.chord_mm, not a.no_ncrit)
    if a.coverage:
        return run_coverage(a.scheme, a.net)
    if a.paper_figs:
        return run_paper_figs(a.scheme, a.net)
    if a.finetune:
        if a.ft_steps < 1:
            ap.error("--ft-steps must be at least 1")
        return run_aspire_test(a.scheme, version=a.net, finetune={"steps": a.ft_steps, "replay": a.replay,
                                                                  "save_anyway": a.ft_save_anyway})
    return run_aspire_test(a.scheme, version=a.net)


if __name__ == "__main__":
    main()