"""Create extra airfoil shapes for XFOIL: Joukowski, ellipses, plates, random smooth (CST), G2Aero subset.

Only writes to data/airfoils_new/ (wiped and rebuilt on every run, so no stale files). It never touches
data/airfoils_uiuc or data/airfoils_gen, so the 2,000 NACA airfoils and the UIUC airfoils stay exactly as they are.

Every number below has a named reason (R1, R2, ...). The run prints the table of choices and saves it to
data/airfoils_new_choices.csv, so the same table can go into the report.

Run:  py gen_new_airfoils.py                       (all families, default counts)
      py gen_new_airfoils.py --g2aero 0            (skip the G2Aero download)
      py gen_new_airfoils.py --te-gap 0.004        (finite trailing edge, 0.4% of chord, on plates/Joukowski/CST)

SOURCES
 [Selig15]   Ananda, Sukumar, Selig 2015, Aerospace Science and Technology 42 (thin flat plates, Re 6e4-1.6e5)
             https://m-selig.ae.illinois.edu/pubs/AnandaSukumarSelig-2015-AeroSciTech-LowReWings.pdf
 [Planform]  Planform effects for low-Re thin wings (cites Reid & Kozak, Null & Shkarayev, Tezuka)
             https://eprints.whiterose.ac.uk/id/eprint/130144/1/JA%20Planform%20proof.pdf
 [InTech]    Elliptic airfoils for UAVs (cites Assel: 5-25% thick; Kwon & Park experiment: 16%)
             https://cdn.intechopen.com/pdfs/34756/InTech-Prediction_of_aerodynamic_characteristics_for_elliptic_airfoils_in_unmanned_aerial_vehicle_applications.pdf
 [NeuralFoil] Sharpe & Hansman, arXiv 2503.16323 v1, Mar 2025 (CST with 8 coefficients per side, sampled from
             database statistics, thickness scatter lognormal sigma 0.15)  https://arxiv.org/pdf/2503.16323
 [DeepONet]  arXiv 2302.00807 (NACA 4-digit camber range 0-0.09)
 [XFOILman]  XFOIL user guide (separation from excessive thickness is a failure case)
             https://archive.aoe.vt.edu/mason/Mason_f/XFOILman.pdf
NOT YET READ (cite and check licence before publishing): G2Aero dataset paper/licence, UIUC database terms, Drela 1989.
"""
import argparse
import hashlib
import shutil
import urllib.request
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ================================================================ settings
SEED = 0
OUT = Path("data/airfoils_new")
PARAMS_CSV = Path("data/airfoils_new_params.csv")
CHOICES_CSV = Path("data/airfoils_new_choices.csv")
FILES_CSV = Path("data/airfoils_new_uiuc_files.csv")
PROVENANCE_NPZ = Path("data/airfoils_new_provenance.npz")
PREVIEW_PNG = Path("data/airfoils_new_preview.png")
UIUC_DIR = Path("data/airfoils_uiuc")
G2AERO_FILE = Path("data/g2aero/curated_airfoils.npz")
G2AERO_URL = "https://data.openei.org/files/6198/curated_airfoils.npz"

# R1  One camber ceiling for every family: 9% of chord.
#     Plate studies report 1-9% [Planform] (one reports up to 12%, where XFOIL separation becomes unreliable);
#     the NACA 4-digit camber range 0-0.09 is the standard parameter range [DeepONet].
CAMBER_MAX = 0.09

# R2  One thickness ceiling for the airfoil-like families (Joukowski has its own, lower one, R7): 25% of chord.
#     Among the sources read, the thickest shapes with published low-Re data are ellipses up to 25% [InTech];
#     XFOIL fails on massive separation from excessive thickness [XFOILman]. Plates: much thinner range (R5).
T_MAX = 0.25

# R3  Smallest thickness any shape may have: 0.5% of chord, equal to the thinnest plate we generate (R5).
MIN_T = 0.005

# R4  "Symmetric" means |camber| < 0.5% of chord (half the smallest camber in thin-plate studies, 1% [Planform]).
#     Joukowski: the share of symmetric shapes is measured on the UIUC training pool at run time.
#     Plates: 50% flat, because the tunnel has one flat and one cambered slab (project choice, not literature).
#     Cambered shapes are drawn with either sign (UIUC contains negative camber); a cambered shape always has
#     |camber| >= this tolerance, so the shares are exact.
SYM_TOL = 0.005
SYM_FRACTION_FALLBACK = 0.20          # used only if the UIUC folder is missing
PLATE_FLAT_FRACTION = 0.50

# R5  Plates: thickness 0.5-4.5% (published plates span 0.25-4.3%: 0.9% [Planform], 4.3% [Selig15], 2.6% earlier
#     work [Selig15]; upper end rounded up to 4.5%); the 0.25% one is below our floor (R3). Elliptical nose with
#     major:minor = 5:1 and tail length from 10:1, the geometry of the plate in [Selig15]: nose length = 5/2 x
#     thickness, tail length = 10/2 x thickness (my reading of "5-to-1" / "10-to-1"). The tail ends in a SHARP wedge
#     (deliberate change: a rounded tail gives XFOIL a poor trailing-edge condition; the rounded case is the
#     ellipse family). Camber line is a parabola (the literature uses a circular arc; the two differ little
#     below 9%). Thickness is offset VERTICALLY from the camber line, so the thickness normal to the camber line
#     is smaller by cos(slope): about 6% at 9% camber near the nose. Realised vertical thickness is saved.
PLATE_T = (0.005, 0.045)
PLATE_NOSE_RATIO = 5.0
PLATE_TAIL_RATIO = 10.0

# R6  Ellipses: 5-25% thick (published studies: 5-25% [InTech], experiment at 16% [InTech]). Evenly spaced, since
#     the ellipse has one parameter. Round trailing edge, as the real ellipse.
ELLIPSE_T = (0.05, 0.25)

# R7  Joukowski: thickness 5-20%, camber up to CAMBER_MAX. NO PUBLISHED RANGE WAS FOUND: chosen to cover the
#     thickness of ordinary airfoils, stated as chosen, not sourced. eps sets thickness, delta sets camber.
#     Trailing edge is a cusp.
JOUK_T = (0.05, 0.20)
JOUK_EPS = (0.03, 0.18)
JOUK_DELTA_MAX = 0.20

# R8  Random smooth airfoils (CST): 8 coefficients per surface [NeuralFoil]. Coefficients are drawn from a
#     multivariate normal fitted to the real UIUC TRAINING airfoils (mean and covariance), then thickness is scaled
#     by a lognormal factor with sigma 0.15 [NeuralFoil] (here the half-thickness is scaled, mean line unchanged).
#     UIUC airfoils the fit reproduces worse than 2% of their own thickness (rms) are left out of the statistics;
#     the 2% is a chosen number, and the run reports how many are dropped.
CST_N_COEF = 8
CST_THICK_SIGMA = 0.15
CST_FIT_REL_MAX = 0.02

# R9  G2Aero shapes are filtered with the same ceilings (R1, R2) and a chord check, then half are chosen as
#     unlike the UIUC training airfoils as possible (greedy farthest point on thickness, its position, camber, its
#     position) and half at random from the same pool (the farthest-point rule alone over-represents extremes).
#     Selection rule is a design choice, not a published one.

# R10 Leakage guard: 20% of the UIUC airfoils, picked by a hash of the file name (repeatable), are HELD OUT. Neither
#     the CST statistics nor the G2Aero reference ever see them, so they can serve as a test pool later. Every
#     generated shape also records its rms distance to the nearest held-out airfoil, so near-copies can be found.
HOLDOUT_FRACTION = 0.20

# R13 Near-copy guard: a generated shape closer than 0.1% of chord (rms over both surfaces) to any HELD-OUT UIUC
#     airfoil is dropped (G2Aero shapes before selection, CST samples as drawn), because it would leak a test
#     airfoil into training. 0.001 is a chosen cut-off; on the first real run, of 2,000 G2Aero shapes 3 were
#     closer than 0.0002, 29 than 0.0005, 43 than 0.001 and 86 than 0.002, so any cut-off between 0.0005 and
#     0.002 removes at most 4.3%. Closest distances are also saved per shape in the parameters file.
DUP_RMS = 0.001

# R11 200 points per surface (cosine spaced): a 0.5% plate has a nose only 0.0125c long; 200 points put 14 points
#     in it (100 gave 8). XFOIL repanels internally; the driver should issue PANE.
NPTS = 200

# R12 Trailing-edge gap: 0 by default (all families sharp, ellipse round). A real model has a finite trailing edge;
#     --te-gap opens plates/Joukowski/CST linearly to that thickness. Value to be set from the tunnel foils.

# R14 Ellipse trailing-edge gap: 0.3% of chord, applied to ELLIPSES ONLY (--ellipse-te-gap overrides it). A true ellipse
#     has a round tail whose two surfaces meet at about 150-180 deg with zero gap; XFOIL reports that as a "sharp
#     trailing edge" and cannot satisfy its trailing-edge condition, so almost nothing converged (run_test.py: 0-5% of
#     the 71 angles; XFOIL stopped with boundary-layer failures and CD = NaN). Opening the tail by 0.4% of chord gave
#     45-56 of 71 angles on 5%, 13% and 25% ellipses (diagnosis). 0.3% is the median trailing-edge gap of the UIUC
#     airfoils with a gap above 0.05% of chord (about 550 of 1,665 files; quartiles 0.2-0.5%; re-measured 07-11). PROVISIONAL: to be confirmed by the gap test
#     at 0.2 / 0.3 / 0.5%, and replaced by the measured thickness of the tunnel foils if that becomes available.
#     Plates, Joukowski and CST keep --te-gap (default 0): a gap helped some of them and hurt others.
ELLIPSE_TE_GAP = 0.003

XG = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, NPTS)))  # 0 -> 1, dense at both ends
CLASS = np.sqrt(XG) * (1.0 - XG)                           # CST class function (round nose, sharp tail)


# ================================================================ helpers
def thickness_camber(yu, yl):
    """Max thickness and signed max camber (value at the largest |mean line|)."""
    mean = 0.5 * (yu + yl)
    return float(np.max(yu - yl)), float(mean[np.argmax(np.abs(mean))])


def is_valid(yu, yl):
    """Finite, upper above lower everywhere, thick enough."""
    return (np.all(np.isfinite(yu)) and np.all(np.isfinite(yl))
            and np.all(yu - yl >= -1e-9) and np.max(yu - yl) >= MIN_T - 1e-12)


def write_dat(path, name, yu, yl):
    """Selig format: name line, then upper surface TE -> LE, then lower surface LE -> TE."""
    x = np.concatenate([XG[::-1], XG[1:]])
    y = np.concatenate([yu[::-1], yl[1:]])
    lines = [name] + [f"{a:.6f} {b:.6f}" for a, b in zip(x, y)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def resample(x, y):
    """Interpolate a surface (any x order) onto XG."""
    order = np.argsort(x)
    return np.interp(XG, x[order], y[order])


def split_surfaces(x, y):
    """Selig-ordered points -> (yu, yl) on XG."""
    le = int(np.argmin(x))
    ya, yb = resample(x[: le + 1], y[: le + 1]), resample(x[le:], y[le:])
    return (ya, yb) if ya.mean() >= yb.mean() else (yb, ya)


def features(yu, yl):
    """Per shape: max thickness, its x/c, signed max camber, its x/c (camber position 0 when symmetric)."""
    th, mean = yu - yl, 0.5 * (yu + yl)
    rows = np.arange(len(mean))
    cam = mean[rows, np.abs(mean).argmax(axis=1)]
    pos = np.where(np.abs(cam) < SYM_TOL, 0.0, XG[np.abs(mean).argmax(axis=1)])
    return np.stack([th.max(axis=1), XG[th.argmax(axis=1)], cam, pos], axis=1)


def open_te(yu, yl, gap):
    """Open the trailing edge linearly to a finite thickness `gap` (0 leaves the shape unchanged)."""
    return yu + 0.5 * gap * XG, yl - 0.5 * gap * XG


def nearest_rms(yu, yl, hold_u, hold_l):
    """For each shape, rms distance (chord fractions) to the nearest held-out UIUC airfoil."""
    if len(hold_u) == 0:
        return np.full(len(yu), np.nan)
    a = np.hstack([yu, yl])
    b = np.hstack([hold_u, hold_l])
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2.0 * a @ b.T
    return np.sqrt(np.maximum(d2, 0.0).min(axis=1) / a.shape[1])


# ================================================================ real airfoil reference (UIUC)
# Parse-error guard, not a design choice: no real airfoil is thicker than 50% or cambered more than 25%, so a file
# reading like that was misparsed (or is not an airfoil) and is left out of every statistic.
SANE_T, SANE_CAMBER = 0.50, 0.25
# Real airfoil files often overlap slightly where upper and lower surface meet (digitisation noise). On the first
# real run 31 popular low-Re airfoils (Eppler, FX, Selig S-series, SD) overlapped by 0.0000-0.0009 chord and were
# wrongly rejected by the strict test; a multi-element airfoil (30p-30n) overlapped by 0.066 and is still rejected.
# Accepted overlaps are removed (upper = max, lower = min) so every reference airfoil has upper >= lower.
UIUC_CROSS_TOL = 0.001


def read_airfoil(path):
    """Selig or Lednicer file -> (yu, yl, is_lednicer) on XG. Lednicer: counts line, upper LE->TE, lower LE->TE."""
    pts = np.loadtxt(path, skiprows=1)
    if pts[0, 0] > 1.5 and pts[0, 1] > 1.5:
        nu, nl = int(round(pts[0, 0])), int(round(pts[0, 1]))
        if len(pts) < 1 + nu + nl:
            raise ValueError("Lednicer counts do not match the rows")
        up, lo = pts[1:1 + nu], pts[1 + nu:1 + nu + nl]
        ya, yb = resample(up[:, 0], up[:, 1]), resample(lo[:, 0], lo[:, 1])
        return (ya, yb, True) if ya.mean() >= yb.mean() else (yb, ya, True)
    yu, yl = split_surfaces(pts[:, 0], pts[:, 1])
    return yu, yl, False


def is_holdout(name, fraction):
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 1000 < round(1000 * fraction)


def load_uiuc(holdout_fraction):
    """UIUC airfoils on XG -> dict with yu, yl, names, holdout mask, status and detail per file."""
    us, ls, names, status, detail, n_led = [], [], [], {}, {}, 0
    for p in sorted(UIUC_DIR.glob("*.dat")):
        try:
            yu, yl, led = read_airfoil(p)
        except Exception as e:
            status[p.name], detail[p.name] = "unreadable", str(e)[:80]
            continue
        t, m = thickness_camber(yu, yl)
        if (np.all(np.isfinite(yu)) and np.all(np.isfinite(yl)) and np.min(yu - yl) >= -UIUC_CROSS_TOL
                and MIN_T <= t <= SANE_T and abs(m) <= SANE_CAMBER):
            us.append(np.maximum(yu, yl))
            ls.append(np.minimum(yu, yl))
            names.append(p.name)
            n_led += led
        else:
            status[p.name] = "implausible"
            detail[p.name] = f"thickness={t:.3f} camber={m:+.3f} min(upper-lower)={np.min(yu - yl):+.4f}"
    hold = np.array([is_holdout(n, holdout_fraction) for n in names], dtype=bool)
    for n, h in zip(names, hold):
        status[n] = "holdout" if h else "train"
    return dict(yu=np.array(us).reshape(-1, NPTS), yl=np.array(ls).reshape(-1, NPTS), names=names,
                hold=hold, status=status, detail=detail, lednicer=n_led)


# ================================================================ CST
def cst_basis():
    n = CST_N_COEF - 1
    return np.array([comb(n, i) * XG ** i * (1.0 - XG) ** (n - i) for i in range(CST_N_COEF)])


def cst(au, al):
    """Kulfan class-shape-transformation surfaces with a sharp trailing edge."""
    b = cst_basis()
    return CLASS * (np.asarray(au) @ b), CLASS * (np.asarray(al) @ b)


def cst_fit_all(yu, yl):
    """Least-squares CST coefficients for every real airfoil. Returns kept coefficient vectors and counts."""
    a = (cst_basis()[:, 1:-1] * CLASS[1:-1]).T                  # (NPTS-2, CST_N_COEF)
    pinv = np.linalg.pinv(a)
    cu, cl = yu[:, 1:-1] @ pinv.T, yl[:, 1:-1] @ pinv.T
    rms = np.maximum(np.sqrt(np.mean((cu @ a.T - yu[:, 1:-1]) ** 2, axis=1)),
                     np.sqrt(np.mean((cl @ a.T - yl[:, 1:-1]) ** 2, axis=1)))
    keep = rms <= CST_FIT_REL_MAX * (yu - yl).max(axis=1)
    return np.hstack([cu, cl])[keep], int(keep.sum()), len(keep)


# ================================================================ families
def joukowski(eps, delta):
    """Circle centred at (-eps, delta) through z=1, mapped by w = z + 1/z. Returns yu, yl on XG."""
    c = complex(-eps, delta)
    radius = abs(1.0 - c)
    theta = np.angle(1.0 - c) + np.linspace(0.0, 2.0 * np.pi, 6000, endpoint=False)
    z = c + radius * np.exp(1j * theta)
    w = z + 1.0 / z
    te = w[0]                                   # z = 1 maps to the trailing edge, w = 2
    i_le = int(np.argmax(np.abs(w - te)))      # leading edge = farthest point from the trailing edge
    v = te - w[i_le]
    p = (w - w[i_le]) * np.exp(-1j * np.angle(v)) / abs(v)   # leading edge at 0, trailing edge at 1
    a = (p.real[: i_le + 1], p.imag[: i_le + 1])
    b = (np.append(p.real[i_le:], p.real[0]), np.append(p.imag[i_le:], p.imag[0]))
    ya, yb = resample(*a), resample(*b)
    return (ya, yb) if ya.mean() >= yb.mean() else (yb, ya)


def ellipse(t):
    y = t * np.sqrt(XG * (1.0 - XG))
    return y, -y


def plate(t, camber):
    """Thin plate: elliptical nose (5:1), constant thickness, sharp wedge tail (length from the 10:1 ratio)."""
    nose, tail = PLATE_NOSE_RATIO / 2.0 * t, PLATE_TAIL_RATIO / 2.0 * t
    h = np.full_like(XG, t / 2.0)
    n = XG < nose
    h[n] = (t / 2.0) * np.sqrt(np.clip(1.0 - ((nose - XG[n]) / nose) ** 2, 0.0, None))
    k = XG > 1.0 - tail
    h[k] = np.minimum(h[k], (t / 2.0) * (1.0 - XG[k]) / tail)
    arc = 4.0 * camber * XG * (1.0 - XG)
    return arc + h, arc - h


def flags(count, share, rng):
    """Exactly round(share*count) True values, in random order."""
    f = np.zeros(count, dtype=bool)
    f[: int(round(share * count))] = True
    rng.shuffle(f)
    return f


def make_joukowski(count, rng, ctx):
    sym = flags(count, ctx["sym"], rng)
    shapes, tries = [], 0
    while len(shapes) < count and tries < 200 * count:
        tries += 1
        eps = rng.uniform(*JOUK_EPS)
        delta = 0.0 if sym[len(shapes)] else rng.uniform(0.0, JOUK_DELTA_MAX) * rng.choice([-1.0, 1.0])
        yu, yl = open_te(*joukowski(eps, delta), ctx["te_gap"])
        t, m = thickness_camber(yu, yl)
        ok_camber = abs(m) < SYM_TOL if sym[len(shapes)] else SYM_TOL <= abs(m) <= CAMBER_MAX
        if is_valid(yu, yl) and JOUK_T[0] <= t <= JOUK_T[1] and ok_camber:
            shapes.append((f"eps={eps:.4f} delta={delta:+.4f}", yu, yl))
    return shapes, tries


def make_ellipse(count, rng, ctx):
    gap = ctx["ellipse_te_gap"]
    return [(f"t={t:.4f} te_gap={gap:.4f}", *open_te(*ellipse(t), gap))
            for t in np.linspace(*ELLIPSE_T, count)], count


def make_plate(count, rng, ctx):
    flat = flags(count, ctx["plate_flat"], rng)
    shapes = []
    for i in range(count):
        t = rng.uniform(*PLATE_T)
        m = 0.0 if flat[i] else rng.uniform(SYM_TOL, CAMBER_MAX) * rng.choice([-1.0, 1.0])
        yu, yl = open_te(*plate(t, m), ctx["te_gap"])
        shapes.append((f"t={t:.4f} camber={m:+.4f}", yu, yl))
    return shapes, count


def make_cst(count, rng, ctx):
    if ctx["cst_coef"] is None or len(ctx["cst_coef"]) < 50:
        print("cst        skipped: need the UIUC airfoils in", UIUC_DIR)
        return [], 0
    mean, cov = ctx["cst_coef"].mean(axis=0), np.cov(ctx["cst_coef"], rowvar=False)
    ctx["cst_mean"], ctx["cst_cov"] = mean, cov
    shapes, tries = [], 0
    while len(shapes) < count and tries < 200 * count:
        tries += 1
        v = rng.multivariate_normal(mean, cov)
        yu, yl = cst(v[:CST_N_COEF], v[CST_N_COEF:])
        s = float(np.exp(rng.normal(0.0, CST_THICK_SIGMA)))        # thickness scale, mean line unchanged
        mid, half = 0.5 * (yu + yl), 0.5 * (yu - yl) * s
        yu, yl = open_te(mid + half, mid - half, ctx["te_gap"])
        t, m = thickness_camber(yu, yl)
        if is_valid(yu, yl) and t <= T_MAX and abs(m) <= CAMBER_MAX:
            if len(ctx["hold_u"]) and nearest_rms(yu[None], yl[None], ctx["hold_u"], ctx["hold_l"])[0] < DUP_RMS:
                ctx["dup"]["cst"] = ctx["dup"].get("cst", 0) + 1
                continue
            shapes.append((f"thickness_scale={s:.3f}", yu, yl))
    return shapes, tries


# ================================================================ G2Aero
def load_g2aero(path):
    """Read the G2Aero file (19,164 x 1001 x 2); return (yu, yl) on XG for shapes inside the ceilings."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        print(f"downloading G2Aero (about 300 MB) from {G2AERO_URL} ...")
        urllib.request.urlretrieve(G2AERO_URL, part)       # a half-finished download never gets the final name
        part.replace(path)
    shapes = np.load(path)["shapes"]
    out_u, out_l, idx, bad_chord = [], [], [], 0
    for i, s in enumerate(shapes):
        if abs(s[:, 0].min()) > 1e-3 or abs(s[:, 0].max() - 1.0) > 1e-3:   # chord must run 0 -> 1
            bad_chord += 1
            continue
        yu, yl = split_surfaces(s[:, 0], s[:, 1])
        t, m = thickness_camber(yu, yl)
        if is_valid(yu, yl) and t <= T_MAX and abs(m) <= CAMBER_MAX:
            out_u.append(yu)
            out_l.append(yl)
            idx.append(i)
    return np.array(out_u), np.array(out_l), np.array(idx), len(shapes), bad_chord


def pick_spread(yu, yl, count, ref):
    """Greedy farthest-point choice: each pick is as unlike the UIUC shapes and earlier picks as possible."""
    f = features(yu, yl)
    scale = f.std(axis=0) + 1e-9
    f = f / scale
    dist = np.full(len(f), np.inf)
    if len(ref):
        r = ref / scale
        for i in range(0, len(f), 2000):
            dist[i:i + 2000] = np.linalg.norm(f[i:i + 2000, None, :] - r[None], axis=2).min(axis=1)
    chosen = []
    for _ in range(min(count, len(f))):
        j = int(np.argmax(dist)) if np.isfinite(dist).any() else int(np.argmax(np.linalg.norm(f - f.mean(0), axis=1)))
        chosen.append(j)
        dist = np.minimum(dist, np.linalg.norm(f - f[j], axis=1))
        dist[j] = -1.0
    return np.array(chosen, dtype=int)


# ================================================================ self test and table of choices
def selftest():
    """Cheap checks that the shape makers do what the comments say. Stops the run if one fails."""
    yu, yl = ellipse(0.12)
    assert abs(thickness_camber(yu, yl)[0] - 0.12) < 1e-3, "ellipse thickness"
    yu, yl = plate(0.03, 0.0)
    assert abs(thickness_camber(yu, yl)[0] - 0.03) < 1e-4, "flat plate thickness"
    yu, yl = plate(0.03, 0.06)
    assert abs(thickness_camber(yu, yl)[1] - 0.06) < 2e-3, "plate camber"
    assert abs(yu[-1] - yl[-1]) < 1e-9 and abs(yu[0] - yl[0]) < 1e-9, "plate edges must be sharp"
    au = np.array([0.17, 0.16, 0.18, 0.15, 0.14, 0.13, 0.12, 0.12])
    yu, yl = cst(au, -0.8 * au)
    coef, kept, _ = cst_fit_all(yu[None], yl[None])
    assert kept == 1 and np.allclose(coef[0], np.r_[au, -0.8 * au], atol=1e-5), "CST fit round trip"
    yu, yl = open_te(*plate(0.03, 0.0), 0.004)
    assert abs((yu[-1] - yl[-1]) - 0.004) < 1e-9, "trailing edge gap"
    yu, yl = open_te(*ellipse(0.12), 0.003)
    assert abs((yu[-1] - yl[-1]) - 0.003) < 1e-9 and abs(yu[0] - yl[0]) < 1e-9, "ellipse gap only at the trailing edge"


def choices(ctx):
    rows = [
        ("camber ceiling, all families", f"{CAMBER_MAX:.0%}", "R1", "plates report 1-9%; NACA 4-digit range 0-0.09", "[Planform] [DeepONet]"),
        ("thickness ceiling, airfoil-like families", f"{T_MAX:.0%}", "R2", "thickest shapes with published low-Re data (among sources read) are 25% ellipses; XFOIL fails on excess thickness", "[InTech] [XFOILman]"),
        ("thickness floor", f"{MIN_T:.1%}", "R3", "equals the thinnest plate", "this script"),
        ("symmetric share, Joukowski", f"{ctx['sym']:.1%}", "R4", f"measured on {ctx['n_train']} UIUC training airfoils, |camber| < {SYM_TOL:.1%}", "UIUC data"),
        ("flat share, plates", f"{ctx['plate_flat']:.0%}", "R4", "tunnel has one flat and one cambered slab", "project choice"),
        ("plate thickness", f"{PLATE_T[0]:.1%}-{PLATE_T[1]:.1%}", "R5", "published plates 0.25-4.3%, top rounded to 4.5%", "[Planform] [Selig15]"),
        ("plate nose / tail", f"{PLATE_NOSE_RATIO:g}:1 / {PLATE_TAIL_RATIO:g}:1", "R5", "Selig plate geometry; tail made a sharp wedge; thickness measured vertically", "[Selig15]"),
        ("ellipse thickness", f"{ELLIPSE_T[0]:.0%}-{ELLIPSE_T[1]:.0%}", "R6", "published ellipse studies 5-25%", "[InTech]"),
        ("Joukowski thickness / camber", f"{JOUK_T[0]:.0%}-{JOUK_T[1]:.0%} / <= {CAMBER_MAX:.0%}", "R7", "NO PUBLISHED RANGE; chosen to cover ordinary airfoil thickness", "chosen"),
        ("CST coefficients per surface", f"{CST_N_COEF}", "R8", "same as NeuralFoil", "[NeuralFoil]"),
        ("CST sampling", "normal fitted to UIUC train", "R8", f"{ctx['n_fit']} of {ctx['n_fit_all']} training fits within {CST_FIT_REL_MAX:.0%} of own thickness (chosen threshold)", "[NeuralFoil]"),
        ("CST thickness scatter", f"lognormal sigma {CST_THICK_SIGMA}", "R8", "same as NeuralFoil", "[NeuralFoil]"),
        ("G2Aero filter / selection", f"<= {T_MAX:.0%} thick, <= {CAMBER_MAX:.0%} camber; half farthest from UIUC, half random", "R9", "same ceilings; selection rule is a design choice", "chosen"),
        ("UIUC held-out share", f"{HOLDOUT_FRACTION:.0%} ({ctx['n_hold']} airfoils)", "R10", "excluded from CST statistics and G2Aero reference; saved for testing", "this script"),
        ("near-copy cut-off to held-out UIUC", f"rms < {DUP_RMS}", "R13", f"removed: {ctx['dup']}; G2Aero sensitivity 3/29/43/86 of 2000 below 0.0002/0.0005/0.001/0.002", "chosen"),
        ("points per surface", f"{NPTS}", "R11", "14 points in the nose of a 0.5% plate (100 gave 8)", "this script"),
        ("trailing-edge gap", f"{ctx['te_gap']:.3%}", "R12", "0 = sharp; set from the real foils with --te-gap", "this script"),
        ("ellipse trailing-edge gap", f"{ctx['ellipse_te_gap']:.2%}", "R14", "round zero-gap tail does not converge in XFOIL; 0.3% = median gap of UIUC airfoils that have one (quartiles 0.2-0.5%); provisional, to be set from the tunnel foils", "UIUC data, XFOIL test"),
    ]
    return pd.DataFrame(rows, columns=["setting", "value", "ref", "reason", "source"])


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joukowski", type=int, default=500)
    ap.add_argument("--ellipse", type=int, default=300)
    ap.add_argument("--plate", type=int, default=300)
    ap.add_argument("--cst", type=int, default=500)
    ap.add_argument("--g2aero", type=int, default=2000, help="0 skips the G2Aero download")
    ap.add_argument("--g2aero-file", type=Path, default=G2AERO_FILE)
    ap.add_argument("--plate-flat", type=float, default=PLATE_FLAT_FRACTION, help="share of flat plates")
    ap.add_argument("--te-gap", type=float, default=0.0, help="trailing-edge thickness / chord (R12)")
    ap.add_argument("--ellipse-te-gap", type=float, default=ELLIPSE_TE_GAP,
                    help="trailing-edge thickness / chord for ellipses only (R14)")
    ap.add_argument("--holdout", type=float, default=HOLDOUT_FRACTION, help="share of UIUC airfoils held out (R10)")
    a = ap.parse_args()

    selftest()
    u = load_uiuc(a.holdout)
    train = ~u["hold"]
    ctx = dict(sym=SYM_FRACTION_FALLBACK, plate_flat=a.plate_flat, te_gap=a.te_gap, ellipse_te_gap=a.ellipse_te_gap, n_train=int(train.sum()),
               n_hold=int(u["hold"].sum()), cst_coef=None, n_fit=0, n_fit_all=0, cst_mean=None, cst_cov=None,
               hold_u=np.empty((0, NPTS)), hold_l=np.empty((0, NPTS)), dup={})
    ref = np.empty((0, 4))
    if len(u["names"]):
        ref = features(u["yu"][train], u["yl"][train])
        ctx["sym"] = float(np.mean(np.abs(ref[:, 2]) < SYM_TOL))
        ctx["cst_coef"], ctx["n_fit"], ctx["n_fit_all"] = cst_fit_all(u["yu"][train], u["yl"][train])
        allf = features(u["yu"], u["yl"])
        bad = {k: [n for n, s in u["status"].items() if s == k] for k in ("unreadable", "implausible")}
        print(f"UIUC reference: {len(u['names'])} usable airfoils ({ctx['n_train']} train, {ctx['n_hold']} held out), "
              f"thickness {allf[:, 0].min():.3f}-{allf[:, 0].max():.3f}, camber {allf[:, 2].min():+.3f}...{allf[:, 2].max():+.3f}, "
              f"symmetric share (train) {ctx['sym']:.1%}, CST fits kept {ctx['n_fit']}/{ctx['n_fit_all']}")
        print(f"UIUC files read as Lednicer format: {u['lednicer']}; unreadable: {len(bad['unreadable'])} "
              f"{bad['unreadable'][:10]}; implausible: {len(bad['implausible'])} {bad['implausible'][:10]}")
        order_t, order_c = np.argsort(-allf[:, 0])[:3], np.argsort(-np.abs(allf[:, 2]))[:3]
        print("thickest usable: " + ", ".join(f"{u['names'][i]} {allf[i, 0]:.3f}" for i in order_t)
              + " | most cambered: " + ", ".join(f"{u['names'][i]} {allf[i, 2]:+.3f}" for i in order_c))
        pd.DataFrame([(n, s, u["detail"].get(n, "")) for n, s in sorted(u["status"].items())],
                     columns=["file", "status", "detail"]).to_csv(FILES_CSV, index=False)
    else:
        print(f"WARNING: {UIUC_DIR} not found: symmetric share set to {SYM_FRACTION_FALLBACK:.0%}, CST skipped")
    hold_u, hold_l = u["yu"][u["hold"]], u["yl"][u["hold"]]
    ctx["hold_u"], ctx["hold_l"] = hold_u, hold_l

    makers = {"joukowski": (make_joukowski, a.joukowski), "ellipse": (make_ellipse, a.ellipse),
              "plate": (make_plate, a.plate), "cst": (make_cst, a.cst)}
    result = {}
    for k, (family, (fn, count)) in enumerate(makers.items()):
        if count > 0:
            shapes, tries = fn(count, np.random.default_rng([SEED, k]), ctx)
            if shapes:
                result[family] = shapes
                print(f"{family:<10} {len(shapes)} shapes ({tries} tries)")

    if a.g2aero > 0:
        try:
            yu, yl, idx, total, bad_chord = load_g2aero(a.g2aero_file)
            print(f"G2Aero: {len(idx)} of {total} shapes inside the ceilings ({bad_chord} skipped: chord not 0 to 1)")
            if len(hold_u):
                keep = nearest_rms(yu, yl, hold_u, hold_l) >= DUP_RMS
                ctx["dup"]["g2aero"] = int((~keep).sum())
                yu, yl, idx = yu[keep], yl[keep], idx[keep]
                print(f"G2Aero: {ctx['dup']['g2aero']} near-copies of held-out UIUC airfoils removed (rms < {DUP_RMS})")
            n_far = a.g2aero // 2
            far = pick_spread(yu, yl, n_far, ref)
            rest = np.setdiff1d(np.arange(len(yu)), far)
            rnd = np.random.default_rng([SEED, 9]).choice(rest, size=min(a.g2aero - len(far), len(rest)), replace=False)
            result["g2aero"] = ([(f"index={idx[j]} farthest", yu[j], yl[j]) for j in far]
                                + [(f"index={idx[j]} random", yu[j], yl[j]) for j in rnd])
            print(f"G2Aero: {len(far)} farthest-from-UIUC + {len(rnd)} random, reference = {len(ref)} UIUC training airfoils")
        except Exception as e:
            print(f"G2Aero skipped: {e}\n  download {G2AERO_URL}\n  save it as {a.g2aero_file} and rerun")

    if OUT.exists():
        shutil.rmtree(OUT)                       # no stale shapes from earlier runs
    derived = {"joukowski": "analytic", "ellipse": "analytic", "plate": "analytic",
               "cst": "UIUC training statistics", "g2aero": "G2Aero (reference: UIUC training)"}
    records = []
    for family, shapes in result.items():
        folder = OUT / family
        folder.mkdir(parents=True)
        near = nearest_rms(np.array([s[1] for s in shapes]), np.array([s[2] for s in shapes]), hold_u, hold_l)
        for i, (params, yu, yl) in enumerate(shapes):
            name = f"{family}_{i:04d}"
            write_dat(folder / f"{name}.dat", name, yu, yl)
            t, m = thickness_camber(yu, yl)
            records.append(dict(family=family, name=name, thickness=round(t, 4), camber=round(m, 4), params=params,
                                derived_from=derived[family], nearest_heldout_uiuc_rms=round(float(near[i]), 5)))

    df = pd.DataFrame(records)
    PARAMS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PARAMS_CSV, index=False)
    table = choices(ctx)
    table.to_csv(CHOICES_CSV, index=False)
    np.savez(PROVENANCE_NPZ, uiuc_names=np.array(u["names"]), uiuc_holdout=u["hold"],
             cst_mean=ctx["cst_mean"] if ctx["cst_mean"] is not None else np.empty(0),
             cst_cov=ctx["cst_cov"] if ctx["cst_cov"] is not None else np.empty(0))

    fig, axes = plt.subplots(1, len(result), figsize=(4 * len(result), 3), squeeze=False)
    for ax, (family, shapes) in zip(axes[0], result.items()):
        for _, yu, yl in shapes[:: max(1, len(shapes) // 40)]:
            ax.plot(np.concatenate([XG, XG[::-1]]), np.concatenate([yu, yl[::-1]]), lw=0.6)
        ax.set_title(f"{family} ({len(shapes)})")
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(PREVIEW_PNG, dpi=130)

    print("\nfamily      shapes  thickness (min-max)   camber (min-max)     nearest held-out UIUC rms (median, min)")
    for family, g in df.groupby("family"):
        print(f"{family:<11}{len(g):>6}   {g.thickness.min():.3f} - {g.thickness.max():.3f}"
              f"        {g.camber.min():+.3f} - {g.camber.max():+.3f}"
              f"        {g.nearest_heldout_uiuc_rms.median():.4f}, {g.nearest_heldout_uiuc_rms.min():.4f}")
    print("\nchoices and reasons (saved to", CHOICES_CSV, ")")
    for r in table.itertuples(index=False):
        print(f"{r.ref:<4} {r.setting}: {r.value} | {r.reason} | {r.source}")
    print(f"\nfiles in {OUT}\\<family>\\   parameters in {PARAMS_CSV}   UIUC file status in {FILES_CSV}   picture {PREVIEW_PNG}")


if __name__ == "__main__":
    main()