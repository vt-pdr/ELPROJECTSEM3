"""ml_cohort.py - the model cohort (ten models, all scored the same way on the fixed splits of ml_data.py) and
Task A, tap placement for a new airfoil (section 6b: the layouts; section 6c: one network for any layout, which
scores those layouts and learns how many taps each new airfoil needs).

Run:   py ml_cohort.py --selftest                 (checks of the maths on made-up data; needs no data files)
       py ml_cohort.py                            (the three fast models: gappy_pod, ridge, knn)
       py ml_cohort.py --models all --quick       (all ten models, REF taps only)
       py ml_cohort.py --models all               (all ten models, every tap count: a very long run)
       py ml_cohort.py --models mlp,phys --quick  (any list of models)
       py ml_cohort.py --models inviscid,panel_ml --quick --passes 2   (physics stage: short first test)
       py ml_cohort.py --models inviscid,panel_ml --quick                (physics stage: full training)
       py ml_cohort.py --placement                        (Task A: how many taps and where, for a NEW airfoil; minutes)
       py ml_cohort.py --placement-net                    (one physics + network model for ANY layout; scores Task A with it
                                                          and learns the tap counts from its errors; hours; after --placement.
                                                          Saves its state after EVERY pass: after a crash or Ctrl+C, run the
                                                          same command again and it continues where it stopped.
                                                          Version 2 (01 Dec 2026): Re input, training noise 0.03, angle
                                                          error 2.5 deg, angle fit +-8 deg, nose-weighted training, up to
                                                          100 passes; files placement_net_<split>_v2.*. The v1 files of
                                                          30 Nov 2026 are kept and still readable with --net-version v1)
       py ml_cohort.py --placement-net-rescore            (the saved networks scored again on the current data files, with
                                                          the diagnosis tables; no training; files end in _rescore; minutes)
       py ml_cohort.py --placement-net-report             (the tap-count tables per test split, from the files --placement-net
                                                          saved; trains nothing, writes nothing; seconds)
       add  --net-version v1  to the two commands above to read the v1 networks (30 Nov 2026) instead of v2
       py ml_cohort.py --placement-net-ncrit data\\xfoil_out\\dataset_gen_ncrit4_subset_30pct.npz data\\xfoil_out\\dataset_uiuc_ncrit4_subset_30pct.npz
                                                          (5 Dec 2026, Fix 4: networks for ANOTHER XFOIL Ncrit. The first
                                                          NCRIT_KEEP saved v2 networks are kept unchanged; the others start
                                                          from their saved weights and continue training on these files
                                                          (made by run_full.py --ncrit 4 --airfoils ...). The five are saved
                                                          together as placement_net_<split>_v2nc.pt, so their spread carries
                                                          the transition (Ncrit) uncertainty; then they are scored like
                                                          --placement-net-rescore on the Ncrit 9 files and the error-band
                                                          factor of that scoring is stored with them. Resumes after a stop,
                                                          like --placement-net. Option: --ncrit-base v2 (the networks it
                                                          starts from); --passes (default NCRIT_MAX_PASSES))
       --net-version v2ft / v2nc / v2ncft: networks made FROM saved ones (v2ft and v2ncft by  py aspire_test.py --finetune,
                                                          v2nc by --placement-net-ncrit); --placement-net-rescore and
                                                          --placement-net-report read them like the others
       py ml_cohort.py --placement-for data\\airfoils_uiuc\\naca4412.dat   (Task A applied to any shape file)
       py ml_cohort.py --data-check                       (the same as  py ml_data.py --check : what the XFOIL files hold,
                                                          what training uses and leaves out; reads only)
   Task A options (both commands): --chord-mm 150  --tap-spacing-mm 4  --min-thickness-mm 3  (0 and 0 = no limits)
   options that can be added to any run:
       --scheme random       use the random split instead (shows how much a leaky split flatters)
       --leave-family plate  train without one family and test on it
       --re-holdout          train without Re = RE_HOLDOUT of ml_data.py
       --passes 150          upper limit of training passes (default MLP_MAX_PASSES; --placement-net: NET_MAX_PASSES)
       --no-knn              leave knn out;   --mlp-quick / --mlp  = the old names for "--models +mlp [--quick]"
   Every combination of options writes its own results file, so no earlier result is overwritten.

THE TASK: K pressure taps (Cp at K of the 100 stored surface points, plus measurement noise) -> the full Cp curve
(100 values), then the normal-force and pitching-moment coefficients by integrating that curve.
Inputs: the tap readings only for the first eight models (no angle of attack, no Re, no shape); the tap readings,
the shape and the angle (with an error) for inviscid and panel_ml; Task A also uses the shape to choose the taps.

DATA (labels from ml_data.py): training = the generated shapes labelled 'train' AND the real UIUC airfoils labelled
  'uiuc_train'; validation = 'val' (generated) and 'val_uiuc' (real), and every error range and tap-count bound is
  calibrated to hold in EACH of the two groups; tests = 'test', 'test_thick', 'test_camber' (generated) and 'test_uiuc'.
THE MODELS (all are fitted on the training airfoils only; the validation airfoils choose each model's settings,
            or, for the networks, the pass at which training stops; the test airfoils are only scored):
  gappy_pod  the classical method. Every Cp curve = mean curve + a mix of r "modes" (the main patterns of the
             training curves, like vibration modes). The mix is fitted to the taps by least squares. Setting: r.
  ridge      the best LINEAR map from tap readings to the full curve, built from the training statistics and
             damped so that noise is not amplified. Setting: the damping.
  knn        nearest neighbours: find the training curves whose values at the taps are closest and average them.
             Setting: how many neighbours.
  gp         Gaussian process: a smooth interpolation between GP_TRAIN_MAX training curves. It also gives its own
             uncertainty (large when the tap readings are far from every training case). Settings: the length
             scale and the noise term. It cannot use all training rows (cost grows with the cube of the rows).
  gbt        gradient-boosted trees: many small decision trees added together, one set of trees for each of the
             first GBT_MODES mode amplitudes, on GBT_TRAIN_MAX training rows. What lies beyond those modes is lost.
  mlp        a feed-forward neural network: tap readings -> the full curve. One network per tap layout, trained
             with fresh noise on the taps in every pass. MLP_SEEDS networks that differ only in their random
             numbers are trained; the prediction is their average and their disagreement is the "spread".
  phys       the same network as mlp, but the training error has two extra terms: the error of the INTEGRATED
             curve (normal force and pitching moment). This is the physics constraint that surface data allows.
             It adds no new information (the forces follow from the curve); it only tells the network that an
             error which shifts the forces is worse than one which does not. A strict PINN needs the flow field.
  set        a set-based attention network. Every tap is a token (position, surface, reading). ONE network handles
             any number and any placement of taps, so it is also scored on the random layouts. It is kept small
             and sees SET_PASS_ROWS random training rows per pass, because it is slow to train on a processor.
  inviscid   (physics only, no taps, no training) the inviscid pressure curve of the airfoil's SHAPE at the row's
             ANGLE, from a panel method (section 4b). It shows how far ideal-flow physics alone is from XFOIL.
  panel_ml   physics + network: the panel-method curve is the starting point and a network (same size and training
             as mlp) learns only what it misses, i.e. the viscous effects (boundary layer, separation, stall). Inputs:
             the taps minus the panel curve at the taps, the panel curve, the angle, and a yes/no flag for shapes on
             which the panel method is unreliable (for those, the mean training curve replaces the panel curve, so
             the taps must carry the information). The angle given has a random error (PANEL_ALPHA_ERR) in
             training and scoring, as in a tunnel; it forces the network to read the real flow from the taps. Its training error has two physical rules on top of the Cp error:
             the pressures of both surfaces meet at the trailing edge (Kutta condition) and Cp <= 1 (Bernoulli), both
             as a penalty only where the prediction leaves the range the XFOIL training curves themselves show.
             inviscid and panel_ml KNOW THE SHAPE AND THE ANGLE (within PANEL_ALPHA_ERR); the others only the taps. State this with
             every result: it is a different, easier task (it matches the tunnel, where the foil and angle are known).
  NOT THE SAME FOR ALL MODELS, to be stated with the results: (1) gbt and the networks are trained once, with
  noise TRAIN_NOISE, and scored at every noise level; the other models get their settings chosen again at each
  noise level. (2) Network sizes, step sizes and the phys weights are fixed values, not tuned. (3) mlp, phys and
  set use all training rows; knn, gbt and gp use samples (KNN_TRAIN_MAX, GBT_TRAIN_MAX, GP_TRAIN_MAX).
  The same seed gives the same network on the same computer and PyTorch version (checked in --selftest).
TAP LAYOUTS: uniform (evenly along the surface points), random (several seeds), qr (pivoted-QR placement on the
  POD modes, the standard sensor-placement method). Candidate taps exclude the leading- and trailing-edge points.
SCORES (never on training airfoils): Cp error over the whole curve, error of the integrated normal force (CN) and
  pitching moment about the quarter chord (CM), per split, family, Re and angle-of-attack band.
  CN and CM come from the pressure alone (the small chordwise-force part is left out), for truth and prediction alike.
UNCERTAINTY (gp, mlp, phys, set): "spread" is the model's own uncertainty per case. It is calibrated on the
  validation rows: the factor is found that makes "error <= factor x spread" true for COVERAGE of the validation
  cases (split conformal prediction); the share of cases for which this holds is then reported per test split.
  A share well below COVERAGE on a test split means the uncertainty cannot be trusted for that kind of airfoil.
SUMMARY also prints: the fewest taps that reach a target error, and whether switching between models by
  airfoil family and angle band (chosen on validation) beats the best single model on test.

Reads: data\\ml_splits.csv (from ml_data.py), the two dataset_*.npz files and, for inviscid and panel_ml, the shape
files in data\\airfoils_gen and data\\airfoils_uiuc. Changes none of them.
Writes: data\\ml_out\\cohort_results_<run>.csv (all scores) and prints a summary; for inviscid and panel_ml also
data\\ml_out\\panel_cache.npz (the panel solutions, reused on the next run while the shape files are unchanged);
Task A writes into data\\ml_out\\placement (models .npz/.pt, results .csv, plots .png; runs without limits end in _nolimits;
files made with the 1..33 tap counts end in _v2, so the 30 Nov 2026 files of the 4..33 counts are kept).
PyTorch is loaded only for the networks (mlp, phys, set, panel_ml, --placement-net); scikit-learn only for gbt.
DATA AUDIT (every run, 01 Dec 2026): shapes whose x does not run from 0 to 1 (pieces of multi-element airfoils) and XFOIL rows
whose stored Cp does not integrate to XFOIL's own CL/CD, or holds impossible Cp, or repeats a row, are left out of training
and scoring; all of them are printed (see shape_audit and row_audit).
A graphics card is used if PyTorch sees one.
"""
import argparse
import copy
import hashlib
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve, qr, solve_triangular
from scipy.stats import spearmanr

import ml_data as md

# =====================================================================================================
# 0. SETTINGS
# =====================================================================================================
SEED = 0
NX = 50                                            # stored points per surface (upper first, then lower)
CAND = np.r_[1:NX - 1, NX + 1:2 * NX - 1]          # the 96 possible tap positions (no leading/trailing-edge point)
TAP_COUNTS = tuple(range(1, 34))                   # EVERY count from 1 to 33 (01 Dec 2026; before: 4, 6, 8, 12, 16, 24,
                                                   # 33). The aim is the FEWEST taps for a target: the old floor of 4 hid
                                                   # whether 1-3 taps do, and the gaps hid the exact count. 33 = the NUMBER
                                                   # of taps stated for the tunnel foil (22 + 11); the layouts do NOT copy
                                                   # the foil's tap positions (not known yet).
PLACE_SUFFIX = "_v2"                               # Task A files made with these counts end in _v2 (the 4..33 files of
                                                   # 30 Nov 2026 have no suffix and are kept unchanged)
NOISE_LEVELS = (0.0, 0.02, 0.05)                   # assumed tap noise in Cp units (standard deviation); not measured yet
RANDOM_SEEDS = (0, 1, 2, 3, 4)                     # random layouts tried per tap count
ALL_MODELS = ("gappy_pod", "ridge", "knn", "gp", "gbt", "mlp", "phys", "set", "inviscid", "panel_ml")
DEFAULT_MODELS = ("gappy_pod", "ridge", "knn")
SLOW_LAYOUTS = ("uniform", "qr")                   # knn, gp, gbt, mlp and phys are fitted per layout, so not on the random ones
POD_RANKS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)     # r tried for gappy POD (only r <= number of taps)
RIDGE_GRID = (1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)   # damping tried, relative to the tap variance
KNN_K = (1, 3, 10)                                 # neighbours tried
KNN_TRAIN_MAX = 100_000                            # knn searches a random sample of the training rows (speed)
GP_TRAIN_MAX = 2000                                # training rows the Gaussian process is built on (random sample)
GP_LENGTHS = (0.5, 1.0, 2.0)                       # length scales tried, in units of (tap spread x sqrt(number of taps))
GP_NUGGETS = (1e-4, 1e-3, 1e-2)                    # noise terms tried, relative to the signal variance
GBT_TRAIN_MAX = 100_000                            # training rows for the trees (random sample)
GBT_MODES = 24                                     # mode amplitudes predicted by the trees (one set of trees each)
GBT_TREES = 200                                    # trees per amplitude
TRAIN_NOISE = 0.02                                 # noise put on the taps while training gbt and the networks (Cp units)
MLP_HIDDEN = (256, 256, 256)                       # units in the hidden layers
MLP_SEEDS = (0, 1, 2, 3, 4)                        # one network per seed; together they are the ensemble
MLP_BATCH = 2048                                   # training rows per step
MLP_LR = 1e-3                                      # starting step size of the AdamW optimiser
MLP_WEIGHT_DECAY = 1e-4                            # weight decay of AdamW (keeps the weights small)
MLP_LR_PATIENCE = 2                                # passes without improvement on validation before the step size is halved
MLP_PATIENCE = 6                                   # passes without improvement on validation before training stops
MLP_MAX_PASSES = 60                                # upper limit of passes through the training rows (option --passes)
PHYS_W_CN = 1.0                                    # weight of the squared normal-force error in the phys training error
PHYS_W_CM = 10.0                                   # weight of the squared moment error. Moderate values, NOT tuned: on the
                                                   # self-test data, weights of 10 and 100 made the Cp curve clearly worse
SET_SEEDS = (0, 1, 2)                              # networks in the set-network ensemble (it is the slowest to train)
SET_WIDTH = 64                                     # size of each token inside the set network (small: it must train on a processor)
SET_PASS_ROWS = 200_000                            # training rows the set network sees per pass (a new random sample each pass)
SET_LAYERS = 2                                     # attention layers
SET_HEADS = 4                                      # attention heads per layer
SET_VAL_COUNTS = (8, 16, 33)                       # uniform layouts used to decide when the set network stops training
PANELS = 160                                       # panels of the panel method (XFOIL used 160 for the data)
PANEL_TE_SHARE = 0.4                               # panel spacing: share of cosine spacing (dense at both ends); the
                                                   # rest is dense at the leading edge only, so trailing-edge panels stay
                                                   # moderate (tiny ones there make cusped tails ill-conditioned)
PANEL_CHECK_TOL = 0.05                             # a shape is flagged unreliable if its Cp at 0, 5 and 10 deg changes by
                                                   # more than this (mean over the curve) when the panels are doubled
PANEL_CP_MIN = -15.0                               # panel Cp is clipped to [PANEL_CP_MIN, 1] (only flagged shapes reach it)
PANEL_ALPHA_ERR = 1.0                              # deg: standard deviation of the error of the angle that inviscid and
                                                   # panel_ml are given (in a tunnel: mounting offset alpha0, wall effects).
                                                   # Assumed, not measured. Without it the network can predict from shape
                                                   # and angle alone and learns to ignore the taps. 0 = exact angle
PANEL_W_KUTTA = 1.0                                # weight of the trailing-edge (Kutta) rule in the panel_ml training error
PANEL_W_CPMAX = 1.0                                # weight of the Cp <= 1 rule
PANEL_RULE_QUANTILE = 0.99                         # the rules only act beyond this quantile of the training curves
COVERAGE = 0.90                                    # share of cases the calibrated uncertainty should cover
TARGETS = (0.10, 0.05, 0.03)                       # Cp RMSE targets for the "fewest taps" table (assumed; no target is set yet)
EVAL_MAX = 20_000                                  # rows scored per split (random sample, same rows for every model)
AUDIT_CHORD_TOL = 0.02                             # data audit: a shape whose x does not run from 0 to 1 within this is
                                                   # left out (pieces of multi-element airfoils: XFOIL's Cp was put on the
                                                   # 0..1 grid without rescaling, so their stored curves are wrong)
AUDIT_CN_ABS, AUDIT_CN_REL = 0.10, 0.05            # data audit: a row is flagged if CN from its stored Cp and XFOIL's
                                                   # CL cos(a) + CD sin(a) differ by more than ABS + REL |CN|
AUDIT_CP_RANGE = (-20.0, 1.05)                     # data audit: a row with Cp outside this range is flagged
AUDIT_MAX_SHARE = 0.02                             # if more than this share of a file's rows is flagged, the RULE is suspect:
                                                   # nothing is left out and a warning is printed instead
ALPHA_EDGES = (-5.0, 0.0, 5.0, 10.0, 15.0, 30.01)
ALPHA_BANDS = ("-5..0", "0..5", "5..10", "10..15", "15..30")
REF = {"taps": 16, "layout": "uniform", "noise": 0.02}     # the case shown in the printed summary
OUT_DIR = Path("data/ml_out")
VAL_SPLITS = md.VAL_LABELS                         # validation: the generated 'val' shapes and the real 'val_uiuc' airfoils
EVAL_SPLITS = {"gen": ("val",) + md.TEST_LABELS["gen"], "uiuc": ("val_uiuc",) + md.TEST_LABELS["uiuc"]}   # rows scored
KEYS = ["split", "family", "re", "band"]
trapz = getattr(np, "trapezoid", None) or np.trapz


# =====================================================================================================
# 1. DATA - WHY: every model must see exactly the same training rows and be scored on exactly the same
#    evaluation rows, taken from the labels of ml_splits.csv. Nothing here looks at test rows for fitting.
# =====================================================================================================
def shape_audit(names, sources, default="gen", path_of=None):
    """Shapes whose x does not run from 0 to 1 (within AUDIT_CHORD_TOL), or that cannot be read. -> {name: reason}.
    WHY: xfoil_core.to_grid put XFOIL's Cp on the fixed 0..1 grid WITHOUT rescaling the chord, so for such a shape (a slat,
    main element or flap of a multi-element airfoil) most grid points lie outside the element and its stored curves are
    copies of the end values. Every call reads the files again (a changed file is checked again)."""
    out = {}
    for n in names:
        try:
            x, _ = read_contour((path_of or shape_path)(n, sources.get(n, default)))
        except Exception as ex:
            out[n] = f"shape file unreadable ({type(ex).__name__})"
            continue
        if abs(x.min()) > AUDIT_CHORD_TOL or abs(x.max() - x.min() - 1) > AUDIT_CHORD_TOL:
            out[n] = f"x runs from {x.min():.3f} to {x.max():.3f}, not 0 to 1 (a piece of a multi-element airfoil?)"
    return out


def row_audit(cp, cl, cd, alpha, xg):
    """Per row: |CN from the stored Cp - XFOIL's CN|, and the reason it is flagged ('' if not): 'CN mismatch' (more than
    AUDIT_CN_ABS + AUDIT_CN_REL |CN|) or 'Cp out of range'. CN = CL cos(alpha) + CD sin(alpha) from XFOIL's own forces;
    a wrongly stored Cp curve cannot match them."""
    a = np.radians(alpha.astype(np.float64))
    cn_x = cl * np.cos(a) + cd * np.sin(a)
    cn_cp = np.empty(len(cp))
    for i in range(0, len(cp), 100_000):                     # in pieces: the memory stays small
        cn_cp[i:i + 100_000] = force_integrals(cp[i:i + 100_000], xg)[0]
    diff = np.abs(cn_cp - cn_x)
    why = np.full(len(cp), "", dtype=object)
    why[diff > AUDIT_CN_ABS + AUDIT_CN_REL * np.abs(cn_x)] = "CN mismatch"
    lo, hi = AUDIT_CP_RANGE
    why[(cp.min(axis=1) < lo) | (cp.max(axis=1) > hi)] = "Cp out of range"
    return diff, why


def load(scheme, leave_family=None, re_holdout=False, rows=False, paths=None):
    """-> (train Cp, evaluation Cp, evaluation table with split/family/re/band/airfoil, xg); with rows=True also
    a table of the training rows (airfoil, alpha), needed by the models that use the shape and the angle.
    paths: the data files as (source 'gen' or 'uiuc', path) pairs; default: ml_data.py's GEN_NPZ and UIUC_NPZ (the
    XFOIL Ncrit 9 files). Another list is used by --placement-net-ncrit and aspire_test.py --finetune."""
    if not md.SPLITS_CSV.exists():
        raise SystemExit(f"{md.SPLITS_CSV} not found. Run  py ml_data.py  first.")
    sp = pd.read_csv(md.SPLITS_CSV)
    label_of = dict(zip(sp.airfoil, sp[f"split_{scheme}"]))
    source_of = dict(zip(sp.airfoil, sp.source))
    trains, evals, metas, xg, train_rows, srcs = [], [], [], None, [], []
    for src, path in (paths or (("gen", md.GEN_NPZ), ("uiuc", md.UIUC_NPZ))):
        path = Path(path)
        if src not in ("gen", "uiuc"):
            raise SystemExit(f"data file {path}: source must be 'gen' or 'uiuc', not {src!r}")
        if not path.exists():
            raise SystemExit(f"{path} not found.")
        srcs.append(src)
        z = np.load(path)
        if xg is None:
            xg = z["xg"]
        elif not np.array_equal(xg, z["xg"]):
            raise SystemExit("the two data files use different x grids")
        airfoil = z["airfoil"]
        label = pd.Series(airfoil).map(label_of).to_numpy(dtype=object)
        fam = np.array([md.family_of(a) if src == "gen" else "uiuc" for a in airfoil], dtype=object)
        re, alpha, cp = z["re"], z["alpha"], z["cp"]
        ok = np.isfinite(cp).all(axis=1)
        if (~ok).any():
            print(f"[data] {src}: {int((~ok).sum())} rows with non-finite Cp left out")
        # ---- data audit (WHY: a wrongly stored curve must not train or score a model; nothing is left out silently)
        names_ = list(pd.unique(airfoil))
        bad_shape = shape_audit(names_, source_of, src)
        in_shape = np.isin(airfoil, list(bad_shape))
        if bad_shape:
            print(f"[audit] {src}: {len(bad_shape)} shape(s) left out ({int(in_shape.sum())} rows, train and test):")
            for n, why in bad_shape.items():
                print(f"    {n} ({label_of.get(n, 'no label')}): {why}")
        ok &= ~in_shape
        if "cl" in z.files and "cd" in z.files:
            diff, why = row_audit(cp, z["cl"].astype(np.float64), z["cd"].astype(np.float64), alpha, z["xg"])
            key = pd.DataFrame({"a": airfoil, "r": re, "al": np.round(alpha.astype(np.float64), 4)})
            why[key.duplicated().to_numpy() & (why == "")] = "duplicate row"
            flag = (why != "") & ok
            q = np.quantile(diff[ok & np.isfinite(diff)], [0.5, 0.9, 0.99, 0.999])
            print(f"[audit] {src}: CN from the stored Cp vs XFOIL's CL/CD, |difference| over {int(ok.sum())} rows: median "
                  f"{q[0]:.4f}, 90% {q[1]:.4f}, 99% {q[2]:.4f}, 99.9% {q[3]:.4f}; flagged {int(flag.sum())} "
                  f"({flag.sum() / max(ok.sum(), 1):.2%}): " +
                  ", ".join(f"{k} {v}" for k, v in pd.Series(why[flag]).value_counts().items()))
            if flag.any():
                top = pd.Series(airfoil[flag]).value_counts()
                print("    airfoils with most flagged rows: " + ", ".join(f"{k} ({v})" for k, v in top.head(12).items()) +
                      (f" ... ({len(top)} airfoils)" if len(top) > 12 else ""))
            if flag.sum() > AUDIT_MAX_SHARE * ok.sum():
                print(f"[audit] WARNING: more than {AUDIT_MAX_SHARE:.0%} of the {src} rows are flagged, so the RULE may be "
                      "wrong rather than the data: NOTHING is left out on this check. Look at the numbers above before using "
                      "the results.")
            else:
                ok &= ~flag
                if flag.any():
                    print(f"[audit] {src}: the {int(flag.sum())} flagged rows are left out (train and test)")
        else:
            print(f"[audit] {src}: no CL/CD in {path.name}; the CN check is skipped")
        unknown = pd.isna(label)
        if unknown.any():
            print(f"[data] {src}: {int(unknown.sum())} rows of airfoils that are not in {md.SPLITS_CSV} left out")
        if src == "gen" and leave_family:
            if leave_family not in set(fam):
                raise SystemExit(f"family '{leave_family}' not found; families: {sorted(set(fam))}")
            label = np.where((fam == leave_family) & np.isin(label, ["train", "val", "test", "test_thick", "test_camber"]),
                             "left_out_family", label)
        tr = ok & np.isin(label, md.TRAIN_LABELS[src])
        if re_holdout:
            held = re == md.RE_HOLDOUT
            print(f"[data] {src} Re hold-out: {int((tr & held).sum())} training rows and "
                  f"{int((ok & np.isin(label, VAL_SPLITS) & held).sum())} validation rows at Re {md.RE_HOLDOUT:g} left out")
            tr &= ~held
            label = np.where(np.isin(label, VAL_SPLITS) & held, "unused", label)
        trains.append(cp[tr].astype(np.float32))
        if rows:
            train_rows.append(pd.DataFrame({"airfoil": airfoil[tr], "alpha": alpha[tr].astype(np.float32),
                                            "re": re[tr].astype(np.float64)}))
        wanted = EVAL_SPLITS[src] + (("left_out_family",) if src == "gen" and leave_family else ())
        rng = np.random.default_rng([SEED, 10, 0 if src == "gen" else 1])
        for s in wanted:
            idx = np.flatnonzero(ok & (label == s))
            if len(idx) > EVAL_MAX:
                idx = np.sort(rng.choice(idx, EVAL_MAX, replace=False))
            evals.append(cp[idx].astype(np.float32))
            metas.append(pd.DataFrame({"split": s, "family": fam[idx], "re": re[idx], "alpha": alpha[idx],
                                       "airfoil": airfoil[idx]}))
        del cp
    train = np.concatenate(trains)
    print("[data] training rows: " + ", ".join(f"{'generated' if s_ == 'gen' else 'UIUC'} {len(t_)}" for s_, t_ in zip(srcs, trains)) +
          f" (labels {md.TRAIN_LABELS['gen'] + md.TRAIN_LABELS['uiuc']})")
    if rows:
        train_rows = pd.concat(train_rows, ignore_index=True)
    meta = pd.concat(metas, ignore_index=True)
    meta["band"] = pd.cut(meta.alpha, ALPHA_EDGES, labels=ALPHA_BANDS, right=False).astype(str)
    if rows:
        return train, np.concatenate(evals), meta, xg, train_rows
    return train, np.concatenate(evals), meta, xg


def train_statistics(train):
    """Mean curve, covariance of the training curves, and the POD modes (strongest first)."""
    n = len(train)
    mu = train.mean(axis=0, dtype=np.float64)
    s = np.zeros((train.shape[1],) * 2)
    for i in range(0, n, 100_000):                         # in pieces, in double precision
        c = train[i:i + 100_000].astype(np.float64) - mu
        s += c.T @ c
    cov = s / n
    w, v = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    return mu, cov, v[:, order], np.maximum(w[order], 0.0)


# =====================================================================================================
# 2. TAP LAYOUTS - WHY: the answer to "how few taps, and where" needs the same models tried on several
#    tap counts and placements. A layout is a list of positions among the 96 candidate points.
# =====================================================================================================
def uniform_taps(k):
    return CAND[np.round(np.linspace(0, len(CAND) - 1, k)).astype(int)]


def tap_layouts(modes):
    """-> list of (layout name, seed, taps as indices into the 100 stored points)."""
    out = []
    for k in TAP_COUNTS:
        out.append(("uniform", 0, uniform_taps(k)))
        _, _, piv = qr(modes[CAND][:, :k].T, pivoting=True, mode="economic")   # pivoted QR on the first k modes
        out.append(("qr", 0, np.sort(CAND[piv[:k]])))
        for s in RANDOM_SEEDS:
            out.append(("random", s, np.sort(np.random.default_rng([SEED, 20, k, s]).choice(CAND, k, replace=False))))
    return out


# =====================================================================================================
# 3. MODELS WITHOUT NETWORKS - each returns the predicted full curves for the tap readings y (rows x taps)
# =====================================================================================================
def gappy_pod_matrix(modes, taps, r):
    """Least-squares fit of r mode amplitudes to the taps: curve = mean + (y - mean at taps) @ M.T"""
    return modes[:, :r] @ np.linalg.pinv(modes[taps][:, :r])


def ridge_matrix(cov, taps, damping):
    """Best linear estimate of the whole curve from the taps; damping is relative to the mean tap variance."""
    c = cov[np.ix_(taps, taps)]
    lam = damping * np.trace(c) / len(taps)
    return np.linalg.solve(c + lam * np.eye(len(taps)), cov[taps]).T


def linear_predict(mu, m, taps, y):
    return (mu + (y.astype(np.float64) - mu[taps]) @ m.T).astype(np.float32)


def knn_neighbours(train_taps, y, kmax, chunk=256):
    """Indices and distances of the kmax nearest training rows for every row of y (nearest first)."""
    tt = (train_taps ** 2).sum(axis=1)
    idx = np.empty((len(y), kmax), dtype=np.int64)
    dist = np.empty((len(y), kmax), dtype=np.float32)
    for s in range(0, len(y), chunk):
        q = y[s:s + chunk]
        d2 = (q ** 2).sum(axis=1)[:, None] + tt[None, :] - 2.0 * q @ train_taps.T
        part = np.argpartition(d2, kmax - 1, axis=1)[:, :kmax]
        pd2 = np.take_along_axis(d2, part, axis=1)
        order = np.argsort(pd2, axis=1)
        idx[s:s + chunk] = np.take_along_axis(part, order, axis=1)
        dist[s:s + chunk] = np.sqrt(np.maximum(np.take_along_axis(pd2, order, axis=1), 0.0))
    return idx, dist


def knn_predict(train_cp, idx, dist, k):
    """Average of the k nearest training curves, weighted by 1 / distance."""
    w = 1.0 / (dist[:, :k] + 1e-6)
    w /= w.sum(axis=1, keepdims=True)
    out = np.zeros((len(idx), train_cp.shape[1]), dtype=np.float32)
    for j in range(k):
        out += w[:, j:j + 1] * train_cp[idx[:, j]]
    return out


def scales(mu, cov, taps):
    """Numbers that bring inputs and outputs to a size of about 1 (training statistics only).
    Inputs: each tap by its own spread. Outputs: ONE number for the whole curve, so a training error in these
    units is the plain Cp error that is also the score (no point of the curve is weighted differently)."""
    return np.sqrt(np.diag(cov)[taps]) + 1e-6, float(np.sqrt(np.trace(cov) / len(cov)))


def gp_kernel(a, b, length):
    """Squared-exponential kernel between the rows of a and b (inputs already scaled)."""
    d2 = (a ** 2).sum(axis=1)[:, None] + (b ** 2).sum(axis=1)[None, :] - 2.0 * a @ b.T
    return np.exp(-0.5 * np.maximum(d2, 0.0) / length ** 2)


def gp_fit(z_train, resid, length, nugget):
    """z_train: scaled tap readings of the GP training rows; resid: their curves minus the mean curve."""
    k = gp_kernel(z_train, z_train, length)
    k[np.diag_indices_from(k)] += nugget
    c = cho_factor(k, lower=True)
    return c, cho_solve(c, resid)


def gp_predict(z_train, fit, length, z, with_var=False, chunk=4000):
    """-> (curves minus the mean curve, share of the prior variance that is left per row, or None)."""
    c, alpha = fit
    out = np.empty((len(z), alpha.shape[1]))
    var = np.empty(len(z)) if with_var else None
    for s in range(0, len(z), chunk):
        ks = gp_kernel(z[s:s + chunk], z_train, length)
        out[s:s + chunk] = ks @ alpha
        if with_var:
            var[s:s + chunk] = np.maximum(1.0 - (solve_triangular(c[0], ks.T, lower=True) ** 2).sum(axis=0), 0.0)
    return out, var


def gbt_fit(x, amplitudes):
    """One set of gradient-boosted trees per mode amplitude. x: noisy tap readings of the training sample."""
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
    except Exception as e:
        raise SystemExit(f"scikit-learn could not be loaded ({type(e).__name__}: {e}). Install it with:  py -m pip install scikit-learn")
    return [HistGradientBoostingRegressor(max_iter=GBT_TREES, learning_rate=0.1, early_stopping=False,
                                          random_state=SEED).fit(x, amplitudes[:, j]) for j in range(amplitudes.shape[1])]


def gbt_predict(trees, mu, modes, y):
    amp = np.stack([t.predict(y) for t in trees], axis=1)
    return (mu + amp @ modes[:, :len(trees)].T).astype(np.float32)


# =====================================================================================================
# 3b. PANEL METHOD - WHY: the physics part of the physics stage. For a known shape it gives the ideal (inviscid,
#     incompressible) pressure curve at any angle in a few milliseconds. Checked against the exact Karman-Trefftz
#     solution in --selftest. It knows nothing of the boundary layer: that is left to the network (panel_ml).
# =====================================================================================================
def vortex_panel(x, y):
    """Linear-strength vortex panel method (Kuethe and Chow, Foundations of Aerodynamics). x, y: closed or slightly
    open contour, CLOCKWISE (trailing edge -> lower surface -> leading edge -> upper surface -> trailing edge),
    n + 1 nodes. Kutta condition: the vortex strengths at the two trailing-edge nodes cancel.
    -> (V0, V90): tangential speed at the panel midpoints (free stream 1) for angles 0 and 90 deg. The problem is
    linear, so for any angle a: V = cos(a) V0 + sin(a) V90 and Cp = 1 - V^2."""
    n = len(x) - 1
    xc, yc = 0.5 * (x[:-1] + x[1:]), 0.5 * (y[:-1] + y[1:])
    s, th = np.hypot(np.diff(x), np.diff(y)), np.arctan2(np.diff(y), np.diff(x))
    X, Y = xc[:, None] - x[None, :-1], yc[:, None] - y[None, :-1]
    ti, tj, sj = th[:, None], th[None, :], s[None, :]
    A = -X * np.cos(tj) - Y * np.sin(tj)
    B = X ** 2 + Y ** 2
    C, D = np.sin(ti - tj), np.cos(ti - tj)
    E = X * np.sin(tj) - Y * np.cos(tj)
    F = np.log(1.0 + sj * (sj + 2.0 * A) / B)
    G = np.arctan2(E * sj, B + A * sj)
    P = X * np.sin(ti - 2.0 * tj) + Y * np.cos(ti - 2.0 * tj)
    Q = X * np.cos(ti - 2.0 * tj) - Y * np.sin(ti - 2.0 * tj)
    cn2 = D + 0.5 * Q * F / sj - (A * C + D * E) * G / sj
    cn1 = 0.5 * D * F + C * G - cn2
    ct2 = C + 0.5 * P * F / sj + (A * D - C * E) * G / sj
    ct1 = 0.5 * C * F - D * G - ct2
    i = np.arange(n)
    cn1[i, i], cn2[i, i], ct1[i, i], ct2[i, i] = -1.0, 1.0, 0.5 * np.pi, 0.5 * np.pi
    an, at = np.zeros((n + 1, n + 1)), np.zeros((n, n + 1))
    an[:n, :n] += cn1
    an[:n, 1:] += cn2
    at[:, :n] += ct1
    at[:, 1:] += ct2
    an[n, 0] = an[n, n] = 1.0                              # Kutta condition
    rhs = np.zeros((n + 1, 2))
    rhs[:n, 0], rhs[:n, 1] = np.sin(th), -np.cos(th)       # no flow through the panels, for alpha = 0 and 90 deg
    v = at @ np.linalg.solve(an, rhs)
    return v[:, 0] + np.cos(th), v[:, 1] + np.sin(th)


def read_contour(path):
    """Shape file (Selig, or Lednicer with a counts line) -> x, y counter-clockwise from the trailing edge over the
    upper surface to the leading edge and back over the lower surface: the order XFOIL reads and writes."""
    p = np.loadtxt(path, skiprows=1)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("not a two-column coordinate file")
    if p[0, 0] > 1.5 and p[0, 1] > 1.5:                    # Lednicer: upper LE -> TE, then lower LE -> TE
        nu, nl = int(round(p[0, 0])), int(round(p[0, 1]))
        up, lo = p[1:1 + nu, :2], p[1 + nu:1 + nu + nl, :2]
        c = np.r_[up[::-1], lo[1:] if np.allclose(lo[0], up[0]) else lo]
    else:
        c = p[:, :2]
    c = c[np.r_[True, np.hypot(*np.diff(c, axis=0).T) > 1e-9]]      # drop repeated points
    if 0.5 * np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1]) < 0:
        c = c[::-1]
    return c[:, 0], c[:, 1]


def repanel(x, y, n_panels):
    """As XFOIL does before its run: a cubic spline through the points (in arc length), then n_panels new panels,
    dense at the leading edge. The trailing-edge gap is left open, as in the file. -> (x, y, index of the LE node)."""
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    sx, sy = CubicSpline(s, x), CubicSpline(s, y)
    fine = np.linspace(0.0, s[-1], 20_001)
    s_le = fine[np.argmin(sx(fine))]                       # leading edge = smallest x, as xfoil_core.to_grid splits
    m = n_panels // 2
    u = np.linspace(0.0, 1.0, m + 1)                       # 0 at the trailing edge, 1 at the leading edge
    b = PANEL_TE_SHARE * 0.5 * (1 - np.cos(np.pi * u)) + (1 - PANEL_TE_SHARE) * np.sin(0.5 * np.pi * u)
    s_new = np.r_[s_le * b, s_le + (s[-1] - s_le) * (1 - b[::-1][1:])]
    return sx(s_new), sy(s_new), m


def panel_speeds(x, y, xg, n_panels=PANELS):
    """Shape (counter-clockwise, as read_contour) -> (V0, V90) on the stored grid: 50 upper then 50 lower points,
    split at the smallest x and interpolated exactly as xfoil_core.to_grid did with the XFOIL curves."""
    xn, yn, m = repanel(x, y, n_panels)
    v0, v90 = vortex_panel(xn[::-1].copy(), yn[::-1].copy())
    out = []
    for v in (v0, v90):
        vn = np.r_[v[0], 0.5 * (v[:-1] + v[1:]), v[-1]][::-1]         # at the nodes, counter-clockwise again
        out.append(np.r_[np.interp(xg, xn[:m + 1][::-1], vn[:m + 1][::-1]), np.interp(xg, xn[m:], vn[m:])])
    return out


def panel_cp(v0, v90, alpha_deg):
    """Inviscid Cp curves for rows of speeds and angles (degrees), clipped to [PANEL_CP_MIN, 1]."""
    a = np.radians(np.asarray(alpha_deg, dtype=np.float64))[:, None]
    return np.clip(1.0 - (np.cos(a) * v0 + np.sin(a) * v90) ** 2, PANEL_CP_MIN, 1.0).astype(np.float32)


def panel_input(v0, v90, bad, alpha_deg, mu):
    """The physics curve the models get: the panel Cp at the given angle, or the mean training curve where the panel
    method is unreliable for that shape (bad)."""
    return np.where(bad[:, None], mu.astype(np.float32)[None, :], panel_cp(v0, v90, alpha_deg))


def one_thread():
    """Many small matrix solves run faster with ONE thread of the maths library (numpy's BLAS); with many threads
    on Windows they can be far slower (the panel step took 65 min on a 10-thread laptop on 27 Nov). Needs
    threadpoolctl (installed with scikit-learn); without it nothing changes."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1)
    except Exception:
        import contextlib
        return contextlib.nullcontext()


def shape_path(name, source):
    return (md.GEN_DIR if source == "gen" else md.gna.UIUC_DIR) / f"{name}.dat"


def panel_table(names, xg):
    """Panel solutions for every airfoil in names. -> (V0, V90 as arrays airfoils x 100, unreliable yes/no).
    Results are kept in panel_cache.npz and reused while the shape file (checked by its hash) and the settings are
    the same. A shape that cannot be solved, or whose result changes by more than PANEL_CHECK_TOL when the panels
    are doubled, is flagged unreliable; all of them are listed."""
    sp = pd.read_csv(md.SPLITS_CSV, usecols=["airfoil", "source"])
    source = dict(zip(sp.airfoil, sp.source))
    settings = f"{PANELS} {PANEL_TE_SHARE} {PANEL_CHECK_TOL} {np.round(xg, 8).tolist()}"
    path = OUT_DIR / "panel_cache.npz"
    cache = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["settings"]) == settings:
            cache = {n: (h, a, b, f) for n, h, a, b, f in zip(z["names"], z["sha1"], z["v0"], z["v90"], z["unreliable"])}
    v0 = np.zeros((len(names), 2 * NX))
    v90 = np.zeros((len(names), 2 * NX))
    bad = np.zeros(len(names), dtype=bool)
    failed, flagged, solved, t0 = [], [], 0, time.time()
    check = np.radians([0.0, 5.0, 10.0])[:, None]

    def save():                                              # all known solutions, so a stopped run loses little
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        keys = sorted(cache)
        np.savez(path, names=np.array(keys), sha1=np.array([cache[k][0] for k in keys]),
                 v0=np.array([cache[k][1] for k in keys]), v90=np.array([cache[k][2] for k in keys]),
                 unreliable=np.array([cache[k][3] for k in keys]), settings=settings)
    with one_thread():
        for i, n in enumerate(names):
            f = shape_path(n, source.get(n, "gen"))
            if not f.exists():
                raise SystemExit(f"shape file {f} not found (needed by inviscid, panel_ml and --placement)")
            h = hashlib.sha1(f.read_bytes()).hexdigest()
            if n in cache and cache[n][0] == h:
                _, v0[i], v90[i], bad[i] = cache[n]
            else:
                try:
                    x, y = read_contour(f)
                    v0[i], v90[i] = panel_speeds(x, y, xg)
                    a, b = panel_speeds(x, y, xg, 2 * PANELS)
                    c1 = 1 - (np.cos(check) * v0[i] + np.sin(check) * v90[i]) ** 2
                    c2 = 1 - (np.cos(check) * a + np.sin(check) * b) ** 2
                    bad[i] = not (np.isfinite(c1).all() and np.abs(c1 - c2).mean() <= PANEL_CHECK_TOL)
                except Exception as e:                     # unreadable or unsolvable: flagged, speeds 0 (Cp = 1)
                    v0[i], v90[i], bad[i] = 0.0, 0.0, True
                    failed.append(f"{n} ({type(e).__name__}: {str(e)[:50]})")
                cache[n] = (h, v0[i].copy(), v90[i].copy(), bool(bad[i]))
                solved += 1
                if solved % 500 == 0:
                    save()
                    print(f"\r[panel] {solved} shapes solved and saved, {time.time() - t0:.0f} s", end="", flush=True)
            if bad[i] and not any(x.startswith(n + " ") for x in failed):
                flagged.append(n)
    if solved:
        save()
        print(f"\r[panel] {solved} shapes solved ({len(names) - solved} taken from {path}), {time.time() - t0:.0f} s" + " " * 10)
    print(f"[panel] {len(names)} shapes, {PANELS} panels; unreliable: {int(bad.sum())} ({100 * bad.mean():.1f}%) "
          f"- {len(failed)} could not be solved, {len(flagged)} changed by more than {PANEL_CHECK_TOL} with doubled panels")
    for title, items in (("could not be solved", failed), ("changed with doubled panels", flagged)):
        if items:
            print(f"[panel] {title}: {', '.join(items[:30])}{' ...' if len(items) > 30 else ''}")
    return v0, v90, bad


# =====================================================================================================
# 4. NETWORKS (PyTorch) - mlp, phys and set share one training loop, so they are trained the same way.
# =====================================================================================================
def load_torch():
    """PyTorch is imported here, not at the top, so the other models work on a computer without it.
    -> (torch, device). The device is the graphics card if PyTorch can use one, else the processor."""
    try:
        import torch
    except Exception as e:                                   # not installed, or blocked from loading
        raise SystemExit(f"PyTorch could not be loaded ({type(e).__name__}: {e}).\n"
                         "If it is not installed:  py -m pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                         "If Windows blocked it (Application Control policy), Smart App Control is stopping its files.")
    return torch, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_atomic(torch, obj, path):
    """torch.save to a temporary file, then rename it over the old one: a crash during the write leaves the old file intact."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit_network(torch, net, data, batch_loss, val_error, log, batch, lr, max_passes, patience, pass_rows=None, ckpt=None, key=None):
    """The shared training loop. data: training curves (tensor); batch_loss(rows) -> training error of one batch;
    val_error() -> squared Cp error on the validation rows. The pass with the lowest validation error is kept.
    pass_rows: if given, a pass is that many randomly chosen rows instead of all rows.
    ckpt, key: if ckpt is given, the whole training state (weights, optimiser, step size, best pass so far and the random
    number generator) is saved there after EVERY pass. A later call with the same key continues after the last saved pass
    and ends with exactly the same network as an uninterrupted run; a finished network is loaded, not trained again. A
    saved state with another key (other data or settings) is ignored and the network is trained from the start.
    -> record of the training (the network holds the best weights afterwards)."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=MLP_WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=MLP_LR_PATIENCE)
    best, best_state, best_pass, history, t0, spent = np.inf, None, 0, [], time.time(), 0.0

    def record():
        return {"passes": len(history), "best_pass": best_pass, "val_rmse": float(np.sqrt(best)), "history": history,
                "s_per_pass": (spent + time.time() - t0) / len(history), "limit": len(history) - best_pass < patience}

    if ckpt is not None and Path(ckpt).exists():
        try:
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        except Exception as ex:                                  # a damaged file: say so and start this network again
            saved = None
            if log:
                print(f"\n{log} the saved training state {Path(ckpt).name} could not be read ({type(ex).__name__}); this network starts again")
        if saved is not None and saved.get("key") != key:
            if log:
                print(f"\n{log} {Path(ckpt).name} is from a run with other data or settings; this network starts again")
            saved = None
        if saved is not None:
            net.load_state_dict(saved["net"])
            opt.load_state_dict(saved["opt"])
            sched.load_state_dict(saved["sched"])
            best, best_pass, history, spent = float(saved["best"]), int(saved["best_pass"]), list(saved["history"]), float(saved["spent"])
            best_state = saved["best_state"]
            torch.set_rng_state(saved["rng"])
            if saved.get("rng_cuda") and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(saved["rng_cuda"])
            if saved["done"]:
                net.load_state_dict(best_state)
                net.eval()
                if log:
                    print(f"\n{log} already finished in an earlier run ({len(history)} passes): loaded from {Path(ckpt).name}")
                return record()
            if log:
                print(f"\n{log} continuing after pass {len(history)} of an earlier run (saved in {Path(ckpt).name})")
    for p in range(len(history) + 1, max_passes + 1):
        net.train()
        order = torch.randperm(len(data))[:pass_rows]
        for i in range(0, len(order), batch):
            loss = batch_loss(data[order[i:i + batch].to(data.device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(val_error())
        history.append(v)
        sched.step(v)
        if v < best:
            best, best_state, best_pass = v, copy.deepcopy(net.state_dict()), p
        stop = p - best_pass >= patience
        if ckpt is not None:
            save_atomic(torch, {"key": key, "done": bool(stop or p == max_passes), "net": net.state_dict(),
                                "opt": opt.state_dict(), "sched": sched.state_dict(), "best": float(best),
                                "best_pass": int(best_pass), "best_state": best_state, "history": [float(h) for h in history],
                                "spent": spent + time.time() - t0, "rng": torch.get_rng_state(),
                                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}, ckpt)
        if log:
            print(f"\r{log} pass {p}, validation Cp RMSE {np.sqrt(v):.4f} (best {np.sqrt(best):.4f}), "
                  f"{(spent + time.time() - t0) / p:.1f} s per pass" + ("   (saved)" if ckpt is not None else "") + "   ",
                  end="", flush=True)
        if stop:
            break
    net.load_state_dict(best_state)
    net.eval()
    return record()


def force_weights(xg):
    """Vectors wn, wm with CN = curve @ wn and CM = curve @ wm (the trapezoid rule of force_integrals as weights)."""
    w = np.zeros(NX)
    w[:-1] += 0.5 * np.diff(xg)
    w[1:] += 0.5 * np.diff(xg)
    return np.r_[-w, w], -np.r_[-w * (xg - 0.25), w * (xg - 0.25)]


def mlp_train(torch, dev, train, taps, mu, in_scale, out_scale, val_y, val_cp, seed, log="", noise=TRAIN_NOISE,
              hidden=MLP_HIDDEN, batch=MLP_BATCH, lr=MLP_LR, max_passes=MLP_MAX_PASSES, patience=MLP_PATIENCE, phys=None):
    """Train ONE network (mlp, or phys when phys = (wn, wm) from force_weights). train: tensor of the training
    curves on the device. The validation rows (val_y = noisy taps, val_cp = true curves) decide when to stop.
    -> (network with the best weights, record of the training)."""
    torch.manual_seed(1000 * SEED + seed)                    # fixes the start weights, the row order and the noise
    sizes = (len(taps),) + tuple(hidden)
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
    net = torch.nn.Sequential(*layers, torch.nn.Linear(sizes[-1], train.shape[1])).to(dev)
    t_taps = torch.as_tensor(np.asarray(taps), dtype=torch.long, device=dev)
    t_mu = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    t_in = torch.as_tensor(in_scale, dtype=torch.float32, device=dev)
    vx = (torch.as_tensor(np.ascontiguousarray(val_y, dtype=np.float32), device=dev) - t_mu[t_taps]) / t_in
    vt = torch.as_tensor(np.ascontiguousarray(val_cp, dtype=np.float32), device=dev)
    if phys is not None:
        wn, wm = (torch.as_tensor(w, dtype=torch.float32, device=dev) for w in phys)

    def batch_loss(rows):
        x = (rows[:, t_taps] + noise * torch.randn(len(rows), len(taps), device=dev) - t_mu[t_taps]) / t_in
        diff = net(x) - (rows - t_mu) / out_scale
        loss = (diff ** 2).mean()
        if phys is not None:                                 # the same units for all terms: errors divided by out_scale
            loss = loss + PHYS_W_CN * ((diff @ wn) ** 2).mean() + PHYS_W_CM * ((diff @ wm) ** 2).mean()
        return loss

    rec = fit_network(torch, net, train, batch_loss, lambda: ((t_mu + out_scale * net(vx) - vt) ** 2).mean(),
                      log, batch, lr, max_passes, patience)
    return net, rec


def mlp_predict(torch, dev, nets, mu, in_scale, out_scale, taps, y, chunk=20_000):
    """-> (average curve of the networks, their disagreement per row = RMS over the curve of their spread)."""
    mean = np.empty((len(y), len(mu)), dtype=np.float32)
    spread = np.empty(len(y))
    for s in range(0, len(y), chunk):
        x = torch.as_tensor(((y[s:s + chunk] - mu[taps]) / in_scale).astype(np.float32), device=dev)
        with torch.no_grad():
            p = np.stack([n(x).cpu().numpy() for n in nets]).astype(np.float64) * out_scale     # networks x rows x points
        mean[s:s + chunk] = mu + p.mean(axis=0)
        spread[s:s + chunk] = np.sqrt(p.var(axis=0).mean(axis=1))
    return mean, spread


def point_features(xg):
    """What the set network is told about each of the 100 stored points: where it is and on which surface.
    The position is given as the angle t = arccos(1 - 2x) / pi (even along the stored points) and a few waves of it."""
    t = np.arccos(np.clip(1.0 - 2.0 * np.r_[xg, xg], -1.0, 1.0)) / np.pi
    surface = np.r_[-np.ones(NX), np.ones(NX)]               # -1 upper, +1 lower
    waves = [f(k * np.pi * t) for k in (1, 2, 4) for f in (np.sin, np.cos)]
    return np.stack([2.0 * t - 1.0, surface] + waves, axis=1).astype(np.float32)


def set_network(torch, n_features, n_out):
    """Tokens (rows x taps x features) -> attention layers -> average over the taps -> the full curve."""
    class SetNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Linear(n_features, SET_WIDTH)
            layer = torch.nn.TransformerEncoderLayer(SET_WIDTH, SET_HEADS, 2 * SET_WIDTH, dropout=0.0, activation="gelu",
                                                     batch_first=True, norm_first=True)
            self.encoder = torch.nn.TransformerEncoder(layer, SET_LAYERS, enable_nested_tensor=False)
            self.head = torch.nn.Sequential(torch.nn.LayerNorm(SET_WIDTH), torch.nn.Linear(SET_WIDTH, 2 * SET_WIDTH),
                                            torch.nn.SiLU(), torch.nn.Linear(2 * SET_WIDTH, n_out))

        def forward(self, tokens):
            return self.head(self.encoder(self.embed(tokens)).mean(dim=1))
    return SetNet()


def set_tokens(torch, feats, taps, readings_scaled):
    """feats: features of the 100 points (tensor); taps: positions (tensor); readings_scaled: rows x taps."""
    return torch.cat([feats[taps].expand(len(readings_scaled), -1, -1), readings_scaled.unsqueeze(-1)], dim=-1)


def set_train(torch, dev, train, mu, out_scale, feats, val_sets, val_cp, seed, log="", noise=TRAIN_NOISE,
              batch=MLP_BATCH, lr=MLP_LR, max_passes=MLP_MAX_PASSES, patience=MLP_PATIENCE, counts=None, pass_rows=SET_PASS_ROWS):
    """Train ONE set network. Every batch gets a new random number of taps (within `counts`) at new random
    candidate positions, so the network learns every layout. val_sets: [(taps, noisy readings)] of the fixed
    validation layouts. -> (network, record)."""
    torch.manual_seed(1000 * SEED + seed)
    lo, hi = counts or (min(TAP_COUNTS), max(TAP_COUNTS))
    net = set_network(torch, feats.shape[1] + 1, train.shape[1]).to(dev)
    t_mu = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    t_feats = torch.as_tensor(feats, device=dev)
    t_cand = torch.as_tensor(CAND, dtype=torch.long, device=dev)
    vt = torch.as_tensor(np.ascontiguousarray(val_cp, dtype=np.float32), device=dev)
    vals = []
    for taps, y in val_sets:
        tt = torch.as_tensor(np.asarray(taps), dtype=torch.long, device=dev)
        vals.append(set_tokens(torch, t_feats, tt, (torch.as_tensor(np.ascontiguousarray(y, dtype=np.float32), device=dev) - t_mu[tt]) / out_scale))

    def batch_loss(rows):
        k = int(torch.randint(lo, hi + 1, (1,)))
        taps = t_cand[torch.randperm(len(CAND))[:k].to(dev)]
        r = (rows[:, taps] + noise * torch.randn(len(rows), k, device=dev) - t_mu[taps]) / out_scale
        return ((net(set_tokens(torch, t_feats, taps, r)) - (rows - t_mu) / out_scale) ** 2).mean()

    def val_error():
        return sum(((t_mu + out_scale * torch.cat([net(v[i:i + 4096]) for i in range(0, len(v), 4096)]) - vt) ** 2).mean()
                   for v in vals) / len(vals)

    rec = fit_network(torch, net, train, batch_loss, val_error, log, batch, lr, max_passes, patience, pass_rows)
    return net, rec


def set_predict(torch, dev, nets, mu, out_scale, feats, taps, y, chunk=4096):
    """Same outputs as mlp_predict, for any tap layout."""
    t_feats = torch.as_tensor(feats, device=dev)
    tt = torch.as_tensor(np.asarray(taps), dtype=torch.long, device=dev)
    mean = np.empty((len(y), len(mu)), dtype=np.float32)
    spread = np.empty(len(y))
    for s in range(0, len(y), chunk):
        r = torch.as_tensor(((y[s:s + chunk] - mu[taps]) / out_scale).astype(np.float32), device=dev)
        with torch.no_grad():
            tok = set_tokens(torch, t_feats, tt, r)
            p = np.stack([n(tok).cpu().numpy() for n in nets]).astype(np.float64) * out_scale
        mean[s:s + chunk] = mu + p.mean(axis=0)
        spread[s:s + chunk] = np.sqrt(p.var(axis=0).mean(axis=1))
    return mean, spread


def panel_ml_train(torch, dev, t_rows, t_v0, t_v90, t_bad, taps, mu, out_scale, alpha_ms, rules, val, seed, log="",
                   noise=TRAIN_NOISE, hidden=MLP_HIDDEN, batch=MLP_BATCH, lr=MLP_LR, max_passes=MLP_MAX_PASSES,
                   patience=MLP_PATIENCE, alpha_err=PANEL_ALPHA_ERR):
    """Train ONE panel_ml network. t_rows: training rows as [Cp (100), airfoil index, angle] on the device.
    rules = (Kutta tolerance, Cp maximum tolerance) from the training curves. val = tensors of the validation rows:
    (noisy taps, panel curves, angles, unreliable flags, true curves); they decide when training stops.
    -> (network, record)."""
    torch.manual_seed(1000 * SEED + seed)
    k, nc = len(taps), 2 * NX
    sizes = (k + nc + 2,) + tuple(hidden)
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
    net = torch.nn.Sequential(*layers, torch.nn.Linear(sizes[-1], nc)).to(dev)
    t_taps = torch.as_tensor(np.asarray(taps), dtype=torch.long, device=dev)
    t_mu = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    kutta_tol, cpmax_tol = rules

    def inputs(readings, cp_panel, alpha, bad):
        return torch.cat([(readings - cp_panel[:, t_taps]) / out_scale, (cp_panel - t_mu) / out_scale,
                          ((alpha - alpha_ms[0]) / alpha_ms[1]).unsqueeze(1), bad.unsqueeze(1)], dim=1)

    def batch_loss(rows):
        cp, af = rows[:, :nc], rows[:, nc].long()
        alpha = rows[:, nc + 1] + alpha_err * torch.randn(len(rows), device=dev)       # the angle as it is given
        a = torch.deg2rad(alpha).unsqueeze(1)
        cpp = torch.clamp(1 - (torch.cos(a) * t_v0[af] + torch.sin(a) * t_v90[af]) ** 2, PANEL_CP_MIN, 1.0)
        cpp = torch.where(t_bad[af].bool().unsqueeze(1), t_mu, cpp)
        x = inputs(cp[:, t_taps] + noise * torch.randn(len(rows), k, device=dev), cpp, alpha, t_bad[af])
        pred = cpp + out_scale * net(x)
        loss = (((pred - cp) / out_scale) ** 2).mean()
        te = torch.relu((pred[:, NX - 1] - pred[:, 2 * NX - 1]).abs() - kutta_tol) / out_scale
        top = torch.relu(pred - cpmax_tol) / out_scale
        return loss + PANEL_W_KUTTA * (te ** 2).mean() + PANEL_W_CPMAX * (top ** 2).mean()

    vy, vcpp, valpha, vbad, vt = val
    vx = inputs(vy, vcpp, valpha, vbad)
    rec = fit_network(torch, net, t_rows, batch_loss, lambda: ((vcpp + out_scale * net(vx) - vt) ** 2).mean(),
                      log, batch, lr, max_passes, patience)
    return net, rec, inputs


def panel_ml_predict(torch, dev, nets, inputs, out_scale, y, cp_panel, alpha, bad, chunk=20_000):
    """-> (average curve of the networks, their disagreement per row), as mlp_predict."""
    mean = np.empty_like(cp_panel)
    spread = np.empty(len(y))
    for s in range(0, len(y), chunk):
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a[s:s + chunk], dtype=np.float32), device=dev)
        cpp = t(cp_panel)
        x = inputs(t(y), cpp, t(alpha), t(bad))
        with torch.no_grad():
            p = np.stack([n(x).cpu().numpy() for n in nets]).astype(np.float64) * out_scale
        mean[s:s + chunk] = cp_panel[s:s + chunk] + p.mean(axis=0)
        spread[s:s + chunk] = np.sqrt(p.var(axis=0).mean(axis=1))
    return mean, spread


# =====================================================================================================
# 5. SCORES - WHY: one scoring function for every model, so no model is measured differently.
# =====================================================================================================
def force_integrals(cp, xg):
    """Normal-force coefficient and pitching moment about the quarter chord (nose-up positive), from pressure only."""
    d = cp[:, NX:].astype(np.float64) - cp[:, :NX]          # lower minus upper
    return trapz(d, xg, axis=1), -trapz(d * (xg - 0.25), xg, axis=1)


def row_errors(pred, true, true_int, xg):
    cn, cm = force_integrals(pred, xg)
    return (((pred - true) ** 2).mean(axis=1, dtype=np.float64), (cn - true_int[0]) ** 2, (cm - true_int[1]) ** 2)


def score_table(meta, errors, info):
    """Mean squared errors per split / family / Re / angle band (+ the columns of info)."""
    df = meta[KEYS].copy()
    df["cp"], df["cn"], df["cm"] = errors
    g = df.groupby(KEYS, observed=True).agg(n=("cp", "size"), cp_mse=("cp", "mean"), cn_mse=("cn", "mean"),
                                           cm_mse=("cm", "mean")).reset_index()
    for k, v in info.items():
        g[k] = v
    return g


def uncertainty_columns(g, meta, err, spread, is_val):
    """Adds, per split: the size of the spread, how well it follows the real error (rank correlation of the
    rows), the calibration factor found on the VALIDATION rows, and the share of rows it then covers."""
    e, split = np.sqrt(err[0]), meta.split.to_numpy()
    s = np.maximum(spread, 1e-12)
    factor = float(np.quantile(e[is_val] / s[is_val], COVERAGE))
    per = {k: (np.sqrt((spread[split == k] ** 2).mean()), spearmanr(spread[split == k], e[split == k])[0],
               float((e[split == k] <= factor * s[split == k]).mean())) for k in pd.unique(split)}
    g["spread_rms"], g["spread_corr"] = g.split.map(lambda k: per[k][0]), g.split.map(lambda k: per[k][1])
    g["calib_factor"], g["coverage"] = factor, g.split.map(lambda k: per[k][2])
    return g


def rmse(df, col, by):
    """Row-weighted RMSE of a results table over the groups in `by`."""
    t = df.assign(w=df[col] * df.n).groupby(by, observed=True)[["w", "n"]].sum()
    return np.sqrt(t.w / t.n)


# =====================================================================================================
# 6. THE RUN - gbt and the networks are trained first (once per layout); then, for every noise level and
#    tap layout, each model is scored on every evaluation split.
# =====================================================================================================
def run(scheme, leave_family, re_holdout, models=DEFAULT_MODELS, quick=False, max_passes=MLP_MAX_PASSES):
    t0 = time.time()
    models = [m for m in ALL_MODELS if m in models]
    tag = (scheme + (f"_no-{leave_family}" if leave_family else "") + ("_re-holdout" if re_holdout else "") +
           ("_quick" if quick else "") + ("" if tuple(models) == DEFAULT_MODELS else "_" + "-".join(models)) +
           ("" if max_passes == MLP_MAX_PASSES else f"_passes{max_passes}"))
    print(f"=== ml_cohort run '{tag}' === models: {', '.join(models)}")
    physics = {"inviscid", "panel_ml"} & set(models)
    if physics:
        train, ev, meta, xg, train_rows = load(scheme, leave_family, re_holdout, rows=True)
    else:
        train, ev, meta, xg = load(scheme, leave_family, re_holdout)
    is_val = meta.split.isin(VAL_SPLITS).to_numpy()
    if not len(train) or not is_val.any():
        raise SystemExit("no training or validation rows: check ml_splits.csv")
    print(f"[data] training rows {len(train)}; scored rows per split: {meta.split.value_counts().to_dict()}")
    mu, cov, modes, energy = train_statistics(train)
    share = np.cumsum(energy) / energy.sum()
    print("[pod] share of the training variance in the first r modes: " +
          ", ".join(f"r={r}: {100 * share[r - 1]:.2f}%" for r in (2, 4, 8, 16, 32)))
    all_layouts = tap_layouts(modes)
    layouts = all_layouts
    if quick:
        layouts = [l for l in layouts if l[0] in SLOW_LAYOUTS and len(l[2]) == REF["taps"]]
        print(f"[run] quick mode: only {REF['taps']} taps, layouts {', '.join(l[0] for l in layouts)}")
    slow = [l for l in layouts if l[0] in SLOW_LAYOUTS]
    true_int = force_integrals(ev, xg)
    ev_val = ev[is_val]
    out_scale = float(np.sqrt(np.trace(cov) / len(cov)))

    def sample(n, key):                                      # the same random training sample every time
        return train[np.sort(np.random.default_rng([SEED, key]).choice(len(train), min(n, len(train)), replace=False))]

    def val_readings(taps, key):                             # fixed noisy validation taps for the stopping rule
        return ev_val[:, taps] + TRAIN_NOISE * np.random.default_rng([SEED, 50, len(taps), key]).standard_normal(
            (len(ev_val), len(taps))).astype(np.float32)

    if physics:                                              # the inviscid curve of every scored and training row
        names = sorted(set(train_rows.airfoil) | set(meta.airfoil))
        v0, v90, bad = panel_table(names, xg)
        where = {n: i for i, n in enumerate(names)}
        ev_af = meta.airfoil.map(where).to_numpy()
        alpha_given = (meta.alpha.to_numpy() + PANEL_ALPHA_ERR * np.random.default_rng([SEED, 60]).standard_normal(len(meta))
                       ).astype(np.float32)                 # fixed angle errors, the same for every model and run
        panel_ev = panel_input(v0[ev_af], v90[ev_af], bad[ev_af], alpha_given, mu)
        bad_ev = bad[ev_af].astype(np.float32)
        print(f"[panel] angle given to inviscid and panel_ml: true angle + error with standard deviation {PANEL_ALPHA_ERR:g} deg")
        print("[panel] unreliable shapes in the scored rows: " +
              ", ".join(f"{k} {100 * bad_ev[(meta.split == k).to_numpy()].mean():.1f}%" for k in pd.unique(meta.split)))

    # ---- models that are trained once per layout, before the scoring
    fitted = {}
    if "gbt" in models:
        gbt_cp = sample(GBT_TRAIN_MAX, 70)
        r = min(GBT_MODES, len(mu))
        amp = (gbt_cp.astype(np.float64) - mu) @ modes[:, :r]
        print(f"[gbt] {len(gbt_cp)} training rows, {r} mode amplitudes ({100 * share[r - 1]:.2f}% of the variance), "
              f"{GBT_TREES} trees each")
        for n, (layout, seed, taps) in enumerate(slow, 1):
            x = gbt_cp[:, taps] + TRAIN_NOISE * np.random.default_rng([SEED, 71, len(taps), SLOW_LAYOUTS.index(layout)]
                                                                      ).standard_normal((len(gbt_cp), len(taps))).astype(np.float32)
            fitted[("gbt", layout, seed, len(taps))] = gbt_fit(x, amp)
            print(f"\r[gbt] layout {n}/{len(slow)} fitted, {time.time() - t0:.0f} s so far", end="", flush=True)
        print()
    if {"mlp", "phys", "set", "panel_ml"} & set(models):
        torch, dev = load_torch()
        if {"mlp", "phys", "set"} & set(models):
            t_train = torch.from_numpy(train).to(dev)
        print(f"[net] PyTorch {torch.__version__}, device {dev}" +
              (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else f", {torch.get_num_threads()} threads") +
              f"; training noise {TRAIN_NOISE}, at most {max_passes} passes")

        def report(name, n, n_all, what, j, seeds, rec):
            print(f"\r[{name}] {what} {n}/{n_all}, network {j}/{len(seeds)}: {rec['passes']} passes, best was pass "
                  f"{rec['best_pass']}, validation Cp RMSE {rec['val_rmse']:.4f}, {rec['s_per_pass']:.1f} s per pass, "
                  f"{time.time() - t0:.0f} s so far" +
                  (" (stopped by the pass limit, not by the stopping rule)" if rec["limit"] else "") + " " * 20)

        for name in ("mlp", "phys"):
            if name not in models:
                continue
            print(f"[{name}] {len(slow)} layouts x {len(MLP_SEEDS)} networks, hidden layers {MLP_HIDDEN}" +
                  (f", force weights CN {PHYS_W_CN:g} and CM {PHYS_W_CM:g}" if name == "phys" else ""))
            for n, (layout, seed, taps) in enumerate(slow, 1):
                in_scale, _ = scales(mu, cov, taps)
                val_y = val_readings(taps, SLOW_LAYOUTS.index(layout))
                nets = []
                for j, s in enumerate(MLP_SEEDS, 1):
                    what = f"layout ({len(taps)} {layout} taps)"
                    net, rec = mlp_train(torch, dev, t_train, taps, mu, in_scale, out_scale, val_y, ev_val, s,
                                         log=f"[{name}] {what} {n}/{len(slow)}, network {j}/{len(MLP_SEEDS)}:",
                                         max_passes=max_passes, phys=force_weights(xg) if name == "phys" else None)
                    nets.append(net)
                    report(name, n, len(slow), what, j, MLP_SEEDS, rec)
                fitted[(name, layout, seed, len(taps))] = (nets, in_scale)
        if "set" in models:
            feats = point_features(xg)
            val_sets = [(uniform_taps(k), val_readings(uniform_taps(k), 9)) for k in SET_VAL_COUNTS]
            print(f"[set] {len(SET_SEEDS)} networks for ALL layouts ({min(TAP_COUNTS)} to {max(TAP_COUNTS)} taps), width "
                  f"{SET_WIDTH}, {SET_LAYERS} layers, {SET_PASS_ROWS} rows per pass; stopping rule on uniform layouts with {SET_VAL_COUNTS} taps")
            set_nets = []
            for j, s in enumerate(SET_SEEDS, 1):
                net, rec = set_train(torch, dev, t_train, mu, out_scale, feats, val_sets, ev_val, s,
                                     log=f"[set] network {j}/{len(SET_SEEDS)}:", max_passes=max_passes)
                set_nets.append(net)
                report("set", 1, 1, "all layouts", j, SET_SEEDS, rec)
    if "panel_ml" in models:
        tr_af = train_rows.airfoil.map(where).to_numpy()
        te = np.abs(train[:, NX - 1].astype(np.float64) - train[:, 2 * NX - 1])
        rules = (float(np.quantile(te, PANEL_RULE_QUANTILE)), float(np.quantile(train.max(axis=1), PANEL_RULE_QUANTILE)))
        alpha_ms = (float(train_rows.alpha.mean()), float(train_rows.alpha.std()))
        print(f"[panel_ml] training curves: trailing-edge Cp difference median {np.median(te):.4f}, "
              f"{PANEL_RULE_QUANTILE:.0%} below {rules[0]:.4f}; largest Cp per curve {PANEL_RULE_QUANTILE:.0%} below "
              f"{rules[1]:.4f}. The two rules act only beyond these values.")
        t_rows = torch.from_numpy(np.concatenate([train, tr_af[:, None].astype(np.float32),
                                                  train_rows.alpha.to_numpy(np.float32)[:, None]], axis=1)).to(dev)
        t_v0, t_v90 = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (v0, v90))
        t_bad = torch.as_tensor(bad, dtype=torch.float32, device=dev)
        tt = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=dev)
        print(f"[panel_ml] {len(slow)} layouts x {len(MLP_SEEDS)} networks, hidden layers {MLP_HIDDEN}; rule weights "
              f"Kutta {PANEL_W_KUTTA:g}, Cp max {PANEL_W_CPMAX:g}")
        for n, (layout, seed, taps) in enumerate(slow, 1):
            val = (tt(val_readings(taps, SLOW_LAYOUTS.index(layout))), tt(panel_ev[is_val]), tt(alpha_given[is_val]),
                   tt(bad_ev[is_val]), tt(ev_val))
            nets = []
            for j, sd in enumerate(MLP_SEEDS, 1):
                what = f"layout ({len(taps)} {layout} taps)"
                net, rec, inputs = panel_ml_train(torch, dev, t_rows, t_v0, t_v90, t_bad, taps, mu, out_scale, alpha_ms,
                                                  rules, val, sd, log=f"[panel_ml] {what} {n}/{len(slow)}, network "
                                                  f"{j}/{len(MLP_SEEDS)}:", max_passes=max_passes)
                nets.append(net)
                report("panel_ml", n, len(slow), what, j, MLP_SEEDS, rec)
            fitted[("panel_ml", layout, seed, len(taps))] = (nets, inputs)
        del t_rows
    if "knn" in models:
        knn_cp = sample(KNN_TRAIN_MAX, 30)
        print(f"[knn] searching {len(knn_cp)} of the {len(train)} training rows")
    if "gp" in models:
        gp_cp = sample(GP_TRAIN_MAX, 60)
        gp_resid = gp_cp.astype(np.float64) - mu
        print(f"[gp] built on {len(gp_cp)} of the {len(train)} training rows")

    # ---- scoring
    results, n_done = [], 0
    for noise in NOISE_LEVELS:
        noisy = ev[:, CAND] + noise * np.random.default_rng([SEED, 40, int(round(noise * 1e4))]).standard_normal(
            (len(ev), len(CAND))).astype(np.float32)
        col = {int(c): j for j, c in enumerate(CAND)}
        for layout, seed, taps in layouts:
            y = noisy[:, [col[int(t)] for t in taps]]
            info = {"taps": len(taps), "layout": layout, "seed": seed, "noise": noise}
            key = (layout, seed, len(taps))

            def best_of(candidates):
                """candidates: [(setting, predict(rows))]. The setting with the lowest Cp error on the VALIDATION rows
                is chosen; only then is that one model scored on all evaluation rows."""
                best = None
                for setting, predict in candidates:
                    v = ((predict(is_val) - ev_val) ** 2).mean(dtype=np.float64)
                    if best is None or v < best[0]:
                        best = (v, setting, predict)
                return best[1], row_errors(best[2](slice(None)), ev, true_int, xg)

            def add(model, err, setting, spread=None, setting2=np.nan):
                g = score_table(meta, err, {**info, "model": model, "setting": setting, "setting2": setting2})
                usable = spread is not None and float(np.max(spread)) > 0.0     # one network alone has no spread
                results.append(uncertainty_columns(g, meta, err, spread, is_val) if usable else g)

            if "gappy_pod" in models:
                setting, err = best_of([(r, lambda rows, r=r: linear_predict(mu, gappy_pod_matrix(modes, taps, r), taps, y[rows]))
                                        for r in POD_RANKS if r <= len(taps)])
                add("gappy_pod", err, setting)
            if "ridge" in models:
                setting, err = best_of([(d, lambda rows, d=d: linear_predict(mu, ridge_matrix(cov, taps, d), taps, y[rows]))
                                        for d in RIDGE_GRID])
                add("ridge", err, setting)
            if "knn" in models and layout in SLOW_LAYOUTS:
                idx, dist = knn_neighbours(np.ascontiguousarray(knn_cp[:, taps]), y, max(KNN_K))
                setting, err = best_of([(k, lambda rows, k=k: knn_predict(knn_cp, idx[rows], dist[rows], k)) for k in KNN_K])
                add("knn", err, setting)
            if "gp" in models and layout in SLOW_LAYOUTS:
                in_scale, _ = scales(mu, cov, taps)
                zt = (gp_cp[:, taps].astype(np.float64) - mu[taps]) / in_scale
                z = (y.astype(np.float64) - mu[taps]) / in_scale
                best = None
                for length in GP_LENGTHS:
                    for nugget in GP_NUGGETS:
                        ell = length * np.sqrt(len(taps))
                        f = gp_fit(zt, gp_resid, ell, nugget)
                        v = ((gp_predict(zt, f, ell, z[is_val])[0] + mu - ev_val) ** 2).mean()
                        if best is None or v < best[0]:
                            best = (v, length, nugget, f, ell)
                p, var = gp_predict(zt, best[3], best[4], z, with_var=True)
                add("gp", row_errors((mu + p).astype(np.float32), ev, true_int, xg), best[1], out_scale * np.sqrt(var), best[2])
            if ("gbt",) + key in fitted:
                add("gbt", row_errors(gbt_predict(fitted[("gbt",) + key], mu, modes, y), ev, true_int, xg), GBT_MODES)
            for name in ("mlp", "phys"):
                if (name,) + key in fitted:
                    nets, in_scale = fitted[(name,) + key]
                    pred, spread = mlp_predict(torch, dev, nets, mu, in_scale, out_scale, taps, y)
                    add(name, row_errors(pred, ev, true_int, xg), len(nets), spread)       # setting = number of networks
            if "set" in models:
                pred, spread = set_predict(torch, dev, set_nets, mu, out_scale, feats, taps, y)
                add("set", row_errors(pred, ev, true_int, xg), len(set_nets), spread)
            if "inviscid" in models:                         # uses no taps: the same curve for every layout and noise
                add("inviscid", row_errors(panel_ev, ev, true_int, xg), 0)
            if ("panel_ml",) + key in fitted:
                nets, inputs = fitted[("panel_ml",) + key]
                pred, spread = panel_ml_predict(torch, dev, nets, inputs, out_scale, y, panel_ev, alpha_given, bad_ev)
                add("panel_ml", row_errors(pred, ev, true_int, xg), len(nets), spread)
            n_done += 1
            print(f"\r[run] {n_done}/{len(NOISE_LEVELS) * len(layouts)} layouts x noise levels done, "
                  f"{time.time() - t0:.0f} s", end="", flush=True)
    print()
    res = pd.concat(results, ignore_index=True)
    res["cp_rmse"], res["cn_rmse"], res["cm_rmse"] = np.sqrt(res.cp_mse), np.sqrt(res.cn_mse), np.sqrt(res.cm_mse)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"cohort_results_{tag}.csv"
    res.to_csv(path, index=False)
    summary(res)
    print(f"\nsaved: {path} ({len(res)} lines); total time {time.time() - t0:.0f} s")


def summary(res):
    pd.set_option("display.width", 200)
    ref = res[(res.layout == REF["layout"]) & (res.noise == REF["noise"])]
    print(f"\n=== SUMMARY: Cp RMSE, {REF['layout']} taps, noise {REF['noise']} (rows = model, number of taps) ===")
    print(rmse(ref, "cp_mse", ["model", "taps", "split"]).unstack("split").round(4).to_string())
    at = res[(res.taps == REF["taps"]) & (res.noise == REF["noise"])]
    print(f"\n=== tap placement: Cp RMSE on 'test' with {REF['taps']} taps, noise {REF['noise']} (random = all seeds pooled) ===")
    print(rmse(at[at.split == "test"], "cp_mse", ["model", "layout"]).unstack("layout").round(4).to_string())
    print(f"\n=== noise: Cp RMSE on 'test' with {REF['taps']} {REF['layout']} taps ===")
    nz = res[(res.taps == REF["taps"]) & (res.layout == REF["layout"]) & (res.split == "test")]
    print(rmse(nz, "cp_mse", ["model", "noise"]).unstack("noise").round(4).to_string())
    one = ref[ref.taps == REF["taps"]]
    print(f"\n=== forces with {REF['taps']} {REF['layout']} taps, noise {REF['noise']}: RMSE of CN and CM per split ===")
    print(pd.concat({"CN": rmse(one, "cn_mse", ["model", "split"]).unstack("split"),
                     "CM": rmse(one, "cm_mse", ["model", "split"]).unstack("split")}).round(4).to_string())
    print(f"\n=== Reynolds number: Cp RMSE on 'test' with {REF['taps']} {REF['layout']} taps, noise {REF['noise']} ===")
    print(rmse(one[one.split == "test"], "cp_mse", ["model", "re"]).unstack("re").round(4).to_string())
    print(f"\n=== WHICH MODEL WINS WHERE ({REF['taps']} {REF['layout']} taps, noise {REF['noise']}): "
          "winner chosen on 'val', its Cp RMSE on 'test' in brackets ===")
    v = rmse(one[one.split.isin(VAL_SPLITS)], "cp_mse", ["family", "band", "model"]).unstack("model")
    t = rmse(one[one.split == "test"], "cp_mse", ["family", "band", "model"]).unstack("model")
    win = v.idxmin(axis=1)
    cell = [f"{m} ({t.loc[i, m]:.3f})" if i in t.index and pd.notna(t.loc[i, m]) else f"{m} (no test rows)"
            for i, m in win.items()]
    print(pd.Series(cell, index=win.index).unstack("band").reindex(columns=list(ALPHA_BANDS)).fillna("-").to_string())
    # the switch: in every family x band cell use the model that won on 'val'; is that better on 'test' than one model?
    single_val = rmse(one[one.split.isin(VAL_SPLITS)], "cp_mse", ["model"])
    single = rmse(one[one.split == "test"], "cp_mse", ["model"])
    n_cell = one[(one.split == "test") & (one.model == single.index[0])].groupby(["family", "band"]).n.sum()
    fallback = single_val.idxmin()
    chosen = [win[i] if i in win.index else fallback for i in n_cell.index]
    switch = np.sqrt(sum(n * t.loc[i, m] ** 2 for (i, n), m in zip(n_cell.items(), chosen)) / n_cell.sum())
    print(f"\n=== per-region switch (same case): Cp RMSE on 'test' {switch:.4f}; best single model chosen on 'val': "
          f"{fallback} {single[fallback]:.4f} ===\n(the switch uses {len(set(chosen))} different model(s); it is only worth "
          "building if it is clearly below the single model)")
    if "spread_rms" in one and one.spread_rms.notna().any():
        m = one[one.spread_rms.notna()]
        print(f"\n=== uncertainty ({REF['taps']} {REF['layout']} taps, noise {REF['noise']}) ===\n"
              "(spread = the model's own uncertainty, in Cp. rank corr.: 1 = spread follows the real error exactly, 0 = no link.\n"
              f" factor = what the spread must be multiplied by so that it covers {COVERAGE:.0%} of the VALIDATION cases.\n"
              f" covered = share of cases with error <= factor x spread; it should be near {COVERAGE:.2f}. Lower = too confident there.)")
        first = m.groupby(["model", "split"])[["spread_rms", "spread_corr", "calib_factor", "coverage"]].first()
        print(pd.concat([rmse(m, "cp_mse", ["model", "split"]).rename("Cp RMSE"),
                         first.rename(columns={"spread_rms": "spread", "spread_corr": "rank corr.", "calib_factor": "factor",
                                               "coverage": "covered"})], axis=1).round(4).to_string())
    by_taps = res[(res.noise == REF["noise"]) & (res.split == "test") & res.layout.isin(SLOW_LAYOUTS)]
    if by_taps.taps.nunique() > 1:
        r = rmse(by_taps, "cp_mse", ["model", "layout", "taps"])
        print(f"\n=== fewest taps that reach a target Cp RMSE on 'test', noise {REF['noise']} "
              f"(tried: {sorted(int(k) for k in by_taps.taps.unique())}; '-' = not reached) ===")
        rows = {(m, l): [next((str(k) for k, v in g.droplevel([0, 1]).sort_index().items() if v <= tg), "-") for tg in TARGETS]
                for (m, l), g in r.groupby(level=[0, 1])}
        print(pd.DataFrame(rows, index=[f"<= {tg}" for tg in TARGETS]).T.rename_axis(["model", "layout"]).to_string())


# =====================================================================================================
# 6b. TAP PLACEMENT FOR A NEW AIRFOIL (Task A of the Phase-I slides: "give the ML a new airfoil shape, and it tells us
#     how many pressure taps are needed and where; from only those taps it rebuilds the full pressure, CL and CM
#     with an error range"). Run with --placement; apply to a new shape file with --placement-for.
#     HOW IT WORKS
#     1. Reconstruction from ANY tap layout ("panel_ridge", needed because every airfoil gets its own layout):
#        curve = panel curve (shape, given angle) + mean residual + best linear estimate of the rest of the
#        residual from the taps, using the covariance of the residuals of all training rows. Closed form, so it
#        works for any layout without retraining, and it gives its own error per point (posterior variance).
#     2. Labels: for every TRAINING airfoil, its own best taps: chosen one at a time with the reconstruction of
#        step 1 on that airfoil's own curves (all its angles and Re), by the expected Cp error plus weighted CN and
#        CM errors (greedy_ranking). The slide-13 method (POD + QR pivoting per airfoil) is also reported
#        ("oracle_qr"): in testing it chose taps that suit a different reconstruction and left the rear bare.
#     3. Placement model: airfoil shape (thickness and camber at PLACE_STATIONS stations + the panel speeds) ->
#        tap ranking; the first k ranked positions are the layout with k taps. Three methods: "statistics" (the
#        residual statistics of the nearest training shapes are averaged and taps are chosen for them as in 2),
#        "nearest" (the rankings of the nearest training shapes are averaged), "linear" (rankings from a linear
#        map of the shape); method and setting are chosen on the VALIDATION airfoils by the reconstruction error.
#     4. Count model: shape -> expected Cp error for each tap count, learned on the validation airfoils (their
#        errors with predicted layouts are out-of-sample), with a 5-fold cross-validated upper bound (PLACE_SAFE).
#        Taps needed for a target = the fewest k whose predicted (or upper-bound) error meets it.
#     5. Test (test, test_thick, test_camber, test_uiuc airfoils, never used before): error per tap count for
#        uniform, global QR, global best (one layout for all airfoils), PREDICTED (per shape) and ORACLE (the test
#        airfoil's own best taps from its own data, greedy or QR: not available in practice, a reference) layouts;
#        and whether the predicted tap counts really reach the target, against one fixed count for all airfoils.
#     6. Buildable layouts (on by default): every layout must respect the hardware limits of a real model,
#        checked on each airfoil's own shape: taps at least TAP_SPACING_MM apart along the surface, and only
#        where the airfoil is at least MIN_THICKNESS_MM thick (room for the tube). The price of these limits is
#        reported: predicted_free and oracle_free are the same methods without them. NOTE: models often stagger
#        taps along the span, which relaxes the chordwise spacing; then give a smaller --tap-spacing-mm.
# =====================================================================================================
PLACE_STATIONS = 30                                # chord stations for the thickness and camber features
PLACE_NEIGHBOURS = (3, 10, 30)                     # nearest-shape method: neighbours tried
PLACE_LINEAR = (1.0, 10.0, 100.0, 1000.0)          # linear method: damping tried
PLACE_DAMPING = (1e-4, 1e-3, 1e-2, 1e-1)           # panel_ridge damping tried (relative to the tap variance)
PLACE_SAFE = 0.90                                  # the upper bound holds for this share of validation airfoils
PLACE_SHOW = 3                                     # airfoils plotted per test split
PLACE_W_CN = 10.0                                  # weights of the normal-force and moment errors next to the Cp error when
PLACE_W_CM = 100.0                                 # taps are chosen (so the rear of the airfoil is not left bare); not tuned
PLACE_DIR = OUT_DIR / "placement"
CHORD_MM = 150.0                                   # chord of the tunnel foils (user's tunnel notes)
TAP_SPACING_MM = 4.0                               # assumed: least distance between taps along the surface
MIN_THICKNESS_MM = 3.0                             # assumed: least airfoil thickness at a tap (room for the tube)
PLACE_TARGETS = (0.10, 0.05, 0.03)                 # targets for the CHORD-FAIR Cp RMSE (each mm of chord counts equally)
PLACE_TARGET_CN = 0.02                             # target for the normal-force error, used with the main target below
PLACE_MAIN = 0.05                                  # main target: chord-fair Cp RMSE <= 0.05 AND CN error <= 0.02 (user, 28 Nov)


def qr_ranking(resid):
    """Residual curves of one airfoil (rows x 100) -> the 96 candidate positions, most informative first:
    pivoted QR on its first max(TAP_COUNTS) POD modes, each weighted by its singular value (energy first)."""
    c = resid - resid.mean(axis=0)
    _, s, vt = np.linalg.svd(c, full_matrices=False)
    k = min(max(TAP_COUNTS), len(s))
    _, _, piv = qr((s[:k, None] * vt[:k])[:, CAND], pivoting=True, mode="economic")
    return CAND[piv]


def greedy_ranking(q, cov_r, damping_of, wn, wm, geom=None, noise=TRAIN_NOISE):
    """The airfoil's own best taps, chosen ONE AT A TIME with the reconstruction that will actually be used
    (panel_ridge): each step adds the candidate that lowers the expected error most. q: second moment of this
    airfoil's residuals about the training mean residual (100 x 100). Expected error of a layout S, with gain
    K = cov[:,S] (cov[S,S] + lam I)^-1 and E = q - K q[S,:] - q[:,S] K' + K (q[S,S] + noise^2 I) K':
    J = trace(E) / 100 + PLACE_W_CN wn'E wn + PLACE_W_CM wm'E wm  (mean squared Cp error + weighted CN and CM
    errors). geom: hardware limits of this airfoil (tap_geometry); a candidate is only tried if it is allowed and
    far enough from every tap already chosen. -> (the 96 candidate positions, best first; how many of them were
    chosen this way: with limits, fewer than max(TAP_COUNTS) when no allowed position is left)."""
    chosen, left = [], list(CAND)
    for k in range(1, max(TAP_COUNTS) + 1):
        if geom is None:
            cands = left
        else:
            ok, s_mm, dmin = geom
            li = np.searchsorted(CAND, left)
            far = np.ones(len(left), dtype=bool)
            for h in chosen:
                far &= np.abs(s_mm[li] - s_mm[np.searchsorted(CAND, h)]) >= dmin
            cands = [c for c, keep in zip(left, ok[li] & far) if keep]
            if not cands:
                break
        idx = np.array([chosen + [c] for c in cands])                     # candidates x k
        c_ss = cov_r[idx[:, :, None], idx[:, None, :]]
        lam = damping_of(k) * np.trace(c_ss, axis1=1, axis2=2) / k + noise ** 2
        kt = np.linalg.solve(c_ss + lam[:, None, None] * np.eye(k), cov_r[idx])  # K transposed: candidates x k x 100
        qs = q[idx]                                                          # candidates x k x 100
        b = q[idx[:, :, None], idx[:, None, :]] + noise ** 2 * np.eye(k)
        kn, km, qn, qm = kt @ wn, kt @ wm, qs @ wn, qs @ wm
        t2 = (kt * qs).sum((1, 2)) / 100 + PLACE_W_CN * (kn * qn).sum(1) + PLACE_W_CM * (km * qm).sum(1)
        t3 = ((b * (kt @ kt.transpose(0, 2, 1))).sum((1, 2)) / 100 + PLACE_W_CN * np.einsum("ni,nij,nj->n", kn, b, kn)
              + PLACE_W_CM * np.einsum("ni,nij,nj->n", km, b, km))
        j = -2 * t2 + t3                                                     # the constant trace(q W) is left out
        best = int(np.argmin(j))
        chosen.append(cands[best])
        left.remove(cands[best])
        last = dict(zip(cands, j))
    rest = sorted(left, key=lambda c: last.get(c, np.inf)) if geom is None else left
    return np.array(chosen + rest), len(chosen)


def q_compress(q, rank=40):
    """Second-moment matrices (airfoils x 100 x 100) -> (eigenvalues, eigenvectors of the largest `rank`, the rest
    of the diagonal): about 2.5 times smaller, for the saved placement model."""
    w, v = np.linalg.eigh(q.astype(np.float64))
    w, v = w[:, ::-1][:, :rank], v[:, :, ::-1][:, :, :rank]
    rest = np.maximum(np.diagonal(q, axis1=1, axis2=2) - np.einsum("nik,nk,nik->ni", v, w, v), 0.0)
    return w.astype(np.float32), v.astype(np.float32), rest.astype(np.float32)


def q_mix(weights, w, v, rest):
    """Weighted average of compressed second moments -> one 100 x 100 matrix."""
    q = np.einsum("n,nik,nk,njk->ij", weights, v.astype(np.float64), w.astype(np.float64), v.astype(np.float64))
    return q + np.diag(weights @ rest.astype(np.float64))


def ranking_scores(ranking, n=None):
    """Ranking -> score per candidate: 1 for the first, falling to 0 after max(TAP_COUNTS) positions; only the
    first n positions get a score (n = how many were chosen within the hardware limits)."""
    r = max(TAP_COUNTS)
    pos = np.empty(len(CAND))
    pos[np.searchsorted(CAND, ranking)] = np.arange(len(ranking))
    sc = np.maximum(0.0, (r - pos) / r)
    if n is not None:
        sc[pos >= n] = 0.0
    return sc


def tap_geometry(path, chord_mm, spacing_mm, thick_mm, xg):
    """Hardware limits on one airfoil -> (allowed per candidate, position of each candidate along the surface in mm
    (+ upper, - lower, 0 at the leading edge), least spacing in mm). Allowed = local thickness >= thick_mm."""
    yu, yl, _ = md.gna.read_airfoil(path)
    x = md.gna.XG
    su = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(yu)))]
    sl = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(yl)))]
    s_all = np.r_[np.interp(xg, x, su), -np.interp(xg, x, sl)] * chord_mm
    t = np.interp(xg, x, yu - yl) * chord_mm
    return np.r_[t, t][CAND] >= thick_mm, s_all[CAND], float(spacing_mm)


def constrained_top(scores, k, geom):
    """The k best-scored positions that respect the hardware limits (taken in score order), sorted;
    None if k such positions do not exist in that order. Without limits: the k best."""
    if geom is None:
        return top_taps(scores, k)
    ok, s_mm, dmin = geom
    taken = []
    for i in np.argsort(-scores, kind="stable"):
        if ok[i] and all(abs(s_mm[i] - s_mm[j]) >= dmin for j in taken):
            taken.append(i)
            if len(taken) == k:
                return np.sort(CAND[taken])
    return None


def uniform_layout(k, geom):
    """Evenly spaced taps. With limits: k positions spread evenly along the allowed part of the surface (each the
    nearest allowed candidate to its target that keeps the spacing); None if that fails."""
    if geom is None:
        return uniform_taps(k)
    ok, s_mm, dmin = geom
    allowed = np.flatnonzero(ok)
    if len(allowed) < k:
        return None
    taken = []
    for target in np.linspace(s_mm[allowed].min(), s_mm[allowed].max(), k):
        for i in allowed[np.argsort(np.abs(s_mm[allowed] - target), kind="stable")]:
            if i not in taken and all(abs(s_mm[i] - s_mm[j]) >= dmin for j in taken):
                taken.append(i)
                break
        else:
            return None
    return np.sort(CAND[taken])


def max_taps(geom):
    """Most taps that fit on the airfoil within the limits (positions are on one line along the surface, so taking
    them in order, each as soon as it is far enough from the last, gives the maximum)."""
    if geom is None:
        return len(CAND)
    ok, s_mm, dmin = geom
    n, last = 0, -np.inf
    for v in np.sort(s_mm[ok]):
        if v - last >= dmin:
            n, last = n + 1, v
    return n


def top_taps(scores, k):
    """The k candidate positions with the highest scores (ties: lower index first), sorted."""
    return np.sort(CAND[np.argsort(-scores, kind="stable")[:k]])


def pr_gain(cov_r, taps, damping, noise=TRAIN_NOISE):
    """panel_ridge for one layout -> (gain 100 x k, predicted error per point: posterior standard deviation)."""
    c = cov_r[np.ix_(taps, taps)]
    lam = damping * np.trace(c) / len(taps) + noise ** 2
    g = np.linalg.solve(c + lam * np.eye(len(taps)), cov_r[taps]).T
    return g, np.sqrt(np.maximum(np.diag(cov_r - g @ cov_r[taps]), 0.0))


def pr_predict(prior, m_r, g, taps, y):
    """prior: panel curves (rows x 100); y: tap readings (rows x k)."""
    return prior + m_r + (y - prior[:, taps] - m_r[taps]) @ g.T


def shape_geometry(path, stations):
    """Shape file -> thickness and camber at the stations (as ml_data reads shapes)."""
    yu, yl, _ = md.gna.read_airfoil(path)
    u, l = np.interp(stations, md.gna.XG, yu), np.interp(stations, md.gna.XG, yl)
    return np.r_[u - l, 0.5 * (u + l)]


def place_stations():
    return 0.5 * (1 - np.cos(np.linspace(0, np.pi, PLACE_STATIONS + 2)[1:-1]))


def feature_matrix(geo, v0, v90, bad, scale=None):
    """Raw features -> scaled feature matrix. Groups (geometry, panel speeds) get equal weight; unknown values
    (unreliable panel solutions, unreadable shapes) become the training mean. scale: from the training airfoils."""
    raw = np.c_[geo, np.where(bad[:, None], np.nan, np.c_[v0, v90]), bad.astype(float)]
    if scale is None:
        mean, std = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0)
        std[~np.isfinite(std) | (std < 1e-12)] = 1.0
        w = np.r_[np.full(geo.shape[1], 1 / np.sqrt(geo.shape[1])), np.full(2 * v0.shape[1], 1 / np.sqrt(2 * v0.shape[1])), 1.0]
        scale = (np.nan_to_num(mean), std, w)
    mean, std, w = scale
    return np.nan_to_num((raw - mean) / std) * w, scale


def fit_layout_model(method, setting, f_train, s_train):
    """-> function(features) -> predicted scores (airfoils x 96)."""
    if method == "nearest":
        def predict(f):
            d = (f ** 2).sum(1)[:, None] + (f_train ** 2).sum(1)[None, :] - 2 * f @ f_train.T
            nn = np.argsort(d, axis=1)[:, :setting]
            return s_train[nn].mean(axis=1)
        return predict
    x = np.c_[f_train, np.ones(len(f_train))]
    reg = setting * np.eye(x.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(x.T @ x + reg, x.T @ s_train)
    return lambda f: np.c_[f, np.ones(len(f))] @ w


def min_taps(errors, target):
    """errors: (..., len(TAP_COUNTS)) -> fewest tap count with error <= target, or 0 if none reaches it."""
    ok = errors <= target
    first = np.argmax(ok, axis=-1)
    return np.where(ok.any(axis=-1), np.asarray(TAP_COUNTS)[first], 0)


def chord_weights(xg):
    """Weight of each of the 100 points = its share of the chord (both surfaces together sum to 1)."""
    w = np.abs(force_weights(xg)[0])
    return w / w.sum()


def fit_count_model(x, errors, folds, groups=None):
    """Count model: features (airfoils x d, with a column of ones) -> log error, one linear fit per tap count.
    errors: airfoils x len(TAP_COUNTS), NaN where that many taps cannot be built. Damping by 5-fold cross-validation;
    upper bound = the PLACE_SAFE quantile of the cross-validated residuals, taken in every validation group (groups: one
    label per airfoil) and the largest kept, so it holds for real airfoils as well as generated ones.
    -> (weights d x counts, bound per count)."""
    groups = np.zeros(len(x)) if groups is None else np.asarray(groups)
    w = np.full((x.shape[1], errors.shape[1]), np.nan)
    safe = np.full(errors.shape[1], np.nan)
    for c in range(errors.shape[1]):
        ok = np.isfinite(errors[:, c])
        if ok.sum() < 20:                                    # too few airfoils can take this many taps
            continue
        x_, y_, fo = x[ok], np.log(np.maximum(errors[ok, c], 1e-6)), folds[ok]
        best = None
        for lam in (1.0, 10.0, 100.0, 1000.0):
            reg = lam * np.eye(x_.shape[1])
            reg[-1, -1] = 0.0
            cv = np.empty_like(y_)
            for f in range(5):
                tr_, te_ = fo != f, fo == f
                if te_.any() and tr_.any():
                    cv[te_] = x_[te_] @ np.linalg.solve(x_[tr_].T @ x_[tr_] + reg, x_[tr_].T @ y_[tr_])
            if best is None or ((cv - y_) ** 2).mean() < best[0]:
                best = (((cv - y_) ** 2).mean(), lam, cv)
        reg = best[1] * np.eye(x_.shape[1])
        reg[-1, -1] = 0.0
        w[:, c] = np.linalg.solve(x_.T @ x_ + reg, x_.T @ y_)
        res_, g_ok = y_ - best[2], groups[ok]
        safe[c] = max((np.quantile(res_[g_ok == g_], PLACE_SAFE, method="higher") for g_ in np.unique(g_ok) if (g_ok == g_).sum() >= 5),
                      default=np.quantile(res_, PLACE_SAFE, method="higher"))
    return w, safe


def count_table(act_cpw, act_cn, pe_cpw, pe_cn, safe_cpw, safe_cn, fixed):
    """How well the predicted tap counts work on test airfoils, for each chord-fair target and the main target.
    act_*: real errors with the predicted layouts (airfoils x counts, NaN = cannot be built); pe_*: predicted errors."""
    rows = []
    goals = [(f"Cp chord <= {t}", t, None) for t in PLACE_TARGETS] + [(f"MAIN: Cp chord <= {PLACE_MAIN}, CN <= {PLACE_TARGET_CN}",
                                                                       PLACE_MAIN, PLACE_TARGET_CN)]
    for label_, t, tn in goals:
        def ok(cpw, cn):
            with np.errstate(invalid="ignore"):
                return (cpw <= t) & ((cn <= tn) if tn is not None else True)
        line = {"target": label_, "reachable with buildable taps": f"{ok(act_cpw, act_cn).any(axis=1).mean():.0%}"}
        real_ok = ok(act_cpw, act_cn)
        for name, pred_ok in (("predicted", ok(pe_cpw, pe_cn)),
                              ("upper bound", ok(pe_cpw * np.exp(safe_cpw), pe_cn * np.exp(safe_cn)))):
            k = np.where(pred_ok.any(axis=1), np.asarray(TAP_COUNTS)[np.argmax(pred_ok, axis=1)], 0)
            given = k > 0
            met = np.array([g and real_ok[i, TAP_COUNTS.index(k[i])] for i, g in enumerate(given)])
            line[f"{name}: given a count"] = f"{given.mean():.0%}"
            line[f"{name}: mean taps of those"] = f"{k[given].mean():.1f}" if given.any() else "-"
            line[f"{name}: met"] = f"{met.mean():.0%}"
            line[f"{name}: too few"] = f"{(given & ~met).mean():.0%}"
        kf = fixed.get(label_, 0)
        met_f = real_ok[:, TAP_COUNTS.index(kf)] if kf else np.zeros(len(real_ok), dtype=bool)
        line["one fixed count"] = kf if kf else "-"
        line["one fixed count: met"] = f"{met_f.mean():.0%}"
        rows.append(line)
    return pd.DataFrame(rows).set_index("target").T


def nearest_train(f, f_train, chunk=500):
    """Distance (in the scaled shape-feature space of Task A) from each row of f to its nearest training airfoil.
    -> (distances, index of that training airfoil)."""
    d, j = np.empty(len(f)), np.empty(len(f), dtype=int)
    n2 = (f_train ** 2).sum(axis=1)
    for s_ in range(0, len(f), chunk):
        d2 = (f[s_:s_ + chunk] ** 2).sum(axis=1)[:, None] + n2[None, :] - 2.0 * f[s_:s_ + chunk] @ f_train.T
        j[s_:s_ + chunk] = d2.argmin(axis=1)
        d[s_:s_ + chunk] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    return d, j


def fixed_counts(val_cpw, val_cn, groups=None):
    """One tap count for every airfoil per goal: the fewest with which PLACE_SAFE of the validation airfoils reach it,
    in EVERY validation group (groups: one label per airfoil, e.g. the generated 'val' and the real 'val_uiuc' airfoils;
    the largest of the groups' counts is taken, 0 = some group never reaches the target). The 'inverted_cdf' quantile is
    the plain count: it is <= the target exactly when that share of airfoils is."""
    q = lambda e: np.quantile(e, PLACE_SAFE, axis=0, method="inverted_cdf")
    groups = np.zeros(len(val_cpw)) if groups is None else np.asarray(groups)
    per = []
    for g_ in np.unique(groups):
        cpw, cn = val_cpw[groups == g_], val_cn[groups == g_]
        out = {}
        for t in PLACE_TARGETS:
            out[f"Cp chord <= {t}"] = int(min_taps(q(np.nan_to_num(cpw, nan=np.inf)), t))
        with np.errstate(invalid="ignore"):
            both = np.where((cpw <= PLACE_MAIN) & (cn <= PLACE_TARGET_CN), 0.0, np.inf)
        out[f"MAIN: Cp chord <= {PLACE_MAIN}, CN <= {PLACE_TARGET_CN}"] = int(min_taps(q(both), 0.5))
        per.append(out)
    return {k: 0 if any(o[k] == 0 for o in per) else max(o[k] for o in per) for k in per[0]}


def run_placement(scheme, limits=(CHORD_MM, TAP_SPACING_MM, MIN_THICKNESS_MM)):
    t0 = time.time()
    chord, spacing, thick = limits
    constrained = spacing > 0 or thick > 0
    PLACE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"=== tap placement for new airfoils (split '{scheme}'); hardware limits: " +
          (f"chord {chord:g} mm, taps at least {spacing:g} mm apart along the surface, only where the airfoil is at "
           f"least {thick:g} mm thick ===" if constrained else "none ==="))
    train, ev, meta, xg, train_rows = load(scheme, rows=True)
    mu = train.mean(axis=0, dtype=np.float64)
    names = sorted(set(train_rows.airfoil) | set(meta.airfoil))
    v0, v90, bad = panel_table(names, xg)
    where = {n: i for i, n in enumerate(names)}
    # ---- shape features and hardware limits of every airfoil
    sp = pd.read_csv(md.SPLITS_CSV, usecols=["airfoil", "source"])
    source = dict(zip(sp.airfoil, sp.source))
    stations = place_stations()
    geo = np.full((len(names), 2 * PLACE_STATIONS), np.nan)
    geoms, unreadable = [None] * len(names), []
    for i, n in enumerate(names):
        try:
            geo[i] = shape_geometry(shape_path(n, source.get(n, "gen")), stations)
            if constrained:
                geoms[i] = tap_geometry(shape_path(n, source.get(n, "gen")), chord, spacing, thick, xg)
        except Exception as e:
            unreadable.append(f"{n} ({type(e).__name__})")
            if constrained:                                  # limits cannot be checked: no position is allowed
                geoms[i] = (np.zeros(len(CAND), dtype=bool), np.zeros(len(CAND)), float(spacing))
    if unreadable:
        print(f"[place] {len(unreadable)} shapes could not be read (features: training mean; no taps allowed): "
              f"{', '.join(unreadable[:20])}")
    if constrained:
        fit = np.array([max_taps(g) for g in geoms])
        print(f"[place] most taps that fit within the limits: median {np.median(fit):.0f}; fewer than "
              f"{min(TAP_COUNTS)}: {(fit < min(TAP_COUNTS)).sum()} airfoils, fewer than {max(TAP_COUNTS)}: "
              f"{(fit < max(TAP_COUNTS)).sum()} of {len(names)}")
    # ---- residuals of the training rows (panel curve at the given angle) and their statistics
    tr_af = train_rows.airfoil.map(where).to_numpy()
    a_err = PANEL_ALPHA_ERR * np.random.default_rng([SEED, 61]).standard_normal(len(train))
    alpha_tr = train_rows.alpha.to_numpy(np.float64) + a_err
    order = np.argsort(tr_af, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(tr_af[order])) + 1)

    def residuals(g):
        a = tr_af[g[0]]
        return train[g].astype(np.float64) - panel_input(np.broadcast_to(v0[a], (len(g), 2 * NX)), np.broadcast_to(v90[a], (len(g), 2 * NX)),
                                                         np.broadcast_to(bad[a], (len(g),)), alpha_tr[g], mu)
    s1, s2, n_rows = np.zeros(2 * NX), np.zeros((2 * NX, 2 * NX)), 0
    for g in groups:
        r = residuals(g)
        s1 += r.sum(axis=0)
        s2 += r.T @ r
        n_rows += len(g)
    m_r = s1 / n_rows
    cov_r = s2 / n_rows - np.outer(m_r, m_r)
    wn, wm = force_weights(xg)
    # ---- evaluation rows: given angle (same errors as the cohort run), noisy readings at all points
    ev_af = meta.airfoil.map(where).to_numpy()
    alpha_given = meta.alpha.to_numpy() + PANEL_ALPHA_ERR * np.random.default_rng([SEED, 60]).standard_normal(len(meta))
    prior = panel_input(v0[ev_af], v90[ev_af], bad[ev_af], alpha_given, mu).astype(np.float64)
    noisy = ev + REF["noise"] * np.random.default_rng([SEED, 62]).standard_normal(ev.shape).astype(np.float32)
    true_int = force_integrals(ev, xg)
    rows_of = {k: np.flatnonzero(ev_af == k) for k in np.unique(ev_af)}
    split_of = dict(zip(ev_af, meta.split))
    # ---- global rankings and the damping per tap count (chosen on validation with the global QR layout)
    w_, v_ = np.linalg.eigh(cov_r)
    o = np.argsort(w_)[::-1][:max(TAP_COUNTS)]
    global_rank = CAND[qr((np.sqrt(np.maximum(w_[o], 0))[:, None] * v_[:, o].T)[:, CAND], pivoting=True, mode="economic")[2]]
    val_rows = np.flatnonzero(meta.split.isin(VAL_SPLITS).to_numpy())
    damping = {}
    for k in TAP_COUNTS:
        taps = np.sort(global_rank[:k])
        best = min((((pr_predict(prior[val_rows], m_r, pr_gain(cov_r, taps, d)[0], taps, noisy[val_rows][:, taps]) - ev[val_rows]) ** 2).mean(), d)
                   for d in PLACE_DAMPING)
        damping[k] = best[1]
    damping_of = lambda k: damping[min(TAP_COUNTS, key=lambda c: (abs(c - k), c))]
    print(f"[place] panel_ridge damping per tap count (chosen on validation): {damping}")
    full_order = lambda ranking: np.argsort(np.searchsorted(CAND, ranking)).astype(float)
    global_greedy = greedy_ranking(cov_r, cov_r, damping_of, wn, wm)[0]
    sc_global_qr = -full_order(global_rank)                  # score per candidate: higher = earlier in the ranking
    sc_global_best = -full_order(global_greedy)
    # ---- labels: every training airfoil's own best taps (greedy with the reconstruction above, within its limits)
    train_af_ids, train_scores, train_q = [], [], np.empty((len(groups), 2 * NX, 2 * NX), dtype=np.float32)
    for n_done, g in enumerate(groups, 1):
        r = residuals(g) - m_r
        a = tr_af[g[0]]
        train_af_ids.append(a)
        train_q[n_done - 1] = r.T @ r / len(g)
        train_scores.append(ranking_scores(*greedy_ranking(train_q[n_done - 1].astype(np.float64), cov_r, damping_of, wn, wm, geoms[a])))
        if n_done % 250 == 0:
            print(f"\r[place] {n_done}/{len(groups)} training airfoils labelled, {time.time() - t0:.0f} s", end="", flush=True)
    train_af_ids, train_scores = np.array(train_af_ids), np.array(train_scores)
    print(f"\r[place] {len(train_af_ids)} training airfoils labelled (own best taps, chosen one at a time"
          f"{', within the limits' if constrained else ''}), {n_rows} training rows; {time.time() - t0:.0f} s" + " " * 10)
    scale = feature_matrix(geo[train_af_ids], v0[train_af_ids], v90[train_af_ids], bad[train_af_ids])[1]   # training airfoils only
    f_all, _ = feature_matrix(geo, v0, v90, bad, scale=scale)
    f_train = f_all[train_af_ids]
    gains = {}

    def layout_error(af, taps, keep=False):
        """Cp RMSE of panel_ridge on the scored rows of one airfoil with this layout (+ the predicted curves).
        keep=True keeps the gain for re-use (only for layouts shared by many airfoils, to save memory)."""
        key = tuple(taps)
        g, sd = gains[key] if key in gains else pr_gain(cov_r, taps, damping[len(taps)])
        if keep:
            gains[key] = (g, sd)
        rows = rows_of[af]
        pred = pr_predict(prior[rows], m_r, g, taps, noisy[rows][:, taps])
        return np.sqrt(((pred - ev[rows]) ** 2).mean()), pred, sd

    def objective(af, taps):
        """What the taps are chosen for: mean squared Cp error + PLACE_W_CN x CN error^2 + PLACE_W_CM x CM error^2."""
        e, pred, _ = layout_error(af, taps)
        cn, cm = force_integrals(pred, xg)
        rows = rows_of[af]
        return e ** 2 + PLACE_W_CN * ((cn - true_int[0][rows]) ** 2).mean() + PLACE_W_CM * ((cm - true_int[1][rows]) ** 2).mean()

    def layout_model(method, setting, limits_on=True):
        """-> function(features, airfoil indices) -> scores per candidate (taps = constrained_top of the scores)."""
        if method != "statistics":
            fitted_ = fit_layout_model(method, setting, f_train, train_scores)
            return lambda f, afs: fitted_(f)
        near = fit_layout_model("nearest", setting, f_train, np.eye(len(f_train)))   # -> neighbour weights
        return lambda f, afs: np.array([ranking_scores(*greedy_ranking(np.tensordot(wt, train_q, 1).astype(np.float64), cov_r,
                                                                       damping_of, wn, wm, geoms[a] if limits_on else None))
                                        for wt, a in zip(near(f), afs)])

    def errors_for(sc, afs, fn):
        """fn(airfoil, taps) for every airfoil and tap count; NaN where the limits do not allow that many taps."""
        out = np.full((len(afs), len(TAP_COUNTS)), np.nan)
        for i, a in enumerate(afs):
            for j, k in enumerate(TAP_COUNTS):
                taps = constrained_top(sc[i], k, geoms[a])
                if taps is not None:
                    out[i, j] = fn(a, taps)
        return out

    # ---- choose the placement method on the validation airfoils
    val_afs = np.array(sorted(a for a in rows_of if split_of[a] in VAL_SPLITS))
    n_val = np.array([len(rows_of[a]) for a in val_afs])[:, None]
    candidates = ([("statistics", k) for k in PLACE_NEIGHBOURS] + [("nearest", k) for k in PLACE_NEIGHBOURS] +
                  [("linear", l) for l in PLACE_LINEAR])
    scores_val = {}
    for method, setting in candidates:
        sc = layout_model(method, setting)(f_all[val_afs], val_afs)
        scores_val[(method, setting)] = (sc, errors_for(sc, val_afs, lambda a, t: layout_error(a, t)[0]),
                                         errors_for(sc, val_afs, objective))
    common = np.all([np.isfinite(v[2]) for v in scores_val.values()], axis=0)   # compare all methods on the same cases
    best = None
    for (method, setting), (sc, e, j) in scores_val.items():
        cols = [c for c in range(len(TAP_COUNTS)) if common[:, c].any()]
        mean_of = lambda m: np.mean([np.sqrt((m[common[:, c], c] * n_val[common[:, c], 0]).sum() / n_val[common[:, c], 0].sum())
                                     for c in cols])
        score = mean_of(j)
        print(f"[place] {method} {setting}: validation Cp RMSE {mean_of(e ** 2):.4f}, with the weighted CN and CM errors "
              f"{score:.4f} (averaged over {len(cols)} tap counts, on the cases every method can build)")
        if best is None or score < best[0]:
            best = (score, method, setting)
    _, method, setting = best
    print(f"[place] chosen on validation: {method} {setting}")
    predict_scores = layout_model(method, setting)
    # ---- count model (linear rebuild): shape -> log chord-fair Cp error and log CN error per tap count, learned on the
    #      validation airfoils with their predicted layouts (out-of-sample), 5-fold upper bound. --placement-net makes
    #      the same model from the NETWORK's errors, which is the one to use.
    sc_v = scores_val[(method, setting)][0]
    w_chord = chord_weights(xg)

    def cpw_cn(af, taps):
        _, pred, _ = layout_error(af, taps)
        rows = rows_of[af]
        return np.sqrt((((pred - ev[rows]) ** 2) @ w_chord).mean()), np.sqrt(((force_integrals(pred, xg)[0] - true_int[0][rows]) ** 2).mean())
    val_cpw = np.full((len(val_afs), len(TAP_COUNTS)), np.nan)
    val_cn = np.full_like(val_cpw, np.nan)
    for i, a in enumerate(val_afs):
        for j, k in enumerate(TAP_COUNTS):
            taps = constrained_top(sc_v[i], k, geoms[a])
            if taps is not None:
                val_cpw[i, j], val_cn[i, j] = cpw_cn(a, taps)
    xv = np.c_[f_all[val_afs], np.ones(len(val_afs))]
    folds = np.random.default_rng([SEED, 63]).permutation(len(val_afs)) % 5
    val_group = np.array([split_of[a] for a in val_afs])
    w_cpw, safe_cpw = fit_count_model(xv, val_cpw, folds, val_group)
    w_cn, safe_cn = fit_count_model(xv, val_cn, folds, val_group)
    print("[place] count model (linear rebuild): one linear fit per tap count for the chord-fair Cp error and the CN error, "
          "damping by 5-fold on validation")
    fixed = fixed_counts(val_cpw, val_cn, val_group)
    # ---- test
    test_afs = np.array(sorted(a for a in rows_of if split_of[a] not in VAL_SPLITS))
    sc_test = predict_scores(f_all[test_afs], test_afs)
    sc_free = layout_model(method, setting, limits_on=False)(f_all[test_afs], test_afs) if constrained else None
    order_l = ["uniform", "global_qr", "global_best", "predicted", "oracle", "oracle_qr"]
    free_l = ["predicted_free", "oracle_free"] if constrained else []
    xt = np.c_[f_all[test_afs], np.ones(len(test_afs))]
    pe_cpw, pe_cn = np.exp(xt @ w_cpw), np.exp(xt @ w_cn)
    lines, curves = [], []
    for i, a in enumerate(test_afs):
        rows, g_ = rows_of[a], geoms[a]
        r = ev[rows].astype(np.float64) - prior[rows]
        q_own = (r - m_r).T @ (r - m_r) / len(rows)
        own = ranking_scores(*greedy_ranking(q_own, cov_r, damping_of, wn, wm, g_))
        own_qr = -full_order(qr_ranking(r))
        own_free = ranking_scores(*greedy_ranking(q_own, cov_r, damping_of, wn, wm)) if constrained else None
        for k in TAP_COUNTS:
            layouts = [("uniform", uniform_layout(k, g_)), ("global_qr", constrained_top(sc_global_qr, k, g_)),
                       ("global_best", constrained_top(sc_global_best, k, g_)), ("predicted", constrained_top(sc_test[i], k, g_)),
                       ("oracle", constrained_top(own, k, g_)), ("oracle_qr", constrained_top(own_qr, k, g_))]
            if constrained:
                layouts += [("predicted_free", top_taps(sc_free[i], k)), ("oracle_free", top_taps(own_free, k))]
            for name, taps in layouts:
                if taps is None:
                    continue
                e, pred, sd = layout_error(a, taps, keep=name in ("global_qr", "global_best") and not constrained)
                cn, cm = force_integrals(pred, xg)
                lines.append((names[a], split_of[a], md.family_of(names[a]) if source.get(names[a], "gen") == "gen" else "uiuc", k, name,
                              len(rows), e ** 2, (((pred - ev[rows]) ** 2) @ w_chord).mean(),
                              ((cn - true_int[0][rows]) ** 2).mean(), ((cm - true_int[1][rows]) ** 2).mean()))
    res = pd.DataFrame(lines, columns=["airfoil", "split", "family", "taps", "layout", "n", "cp_mse", "cpw_mse", "cn_mse", "cm_mse"])
    # compare layouts only where every one of them can be built (same airfoils and tap counts for all)
    built = res[res.layout.isin(order_l)].groupby(["airfoil", "taps"]).layout.nunique()
    complete = set(built[built == len(order_l)].index)
    res["compared"] = [(af, k) in complete for af, k in zip(res.airfoil, res.taps)]
    pd.set_option("display.width", 200)
    print(f"\n=== Cp RMSE on new airfoils by layout (panel_ridge reconstruction, noise {REF['noise']}, angle error "
          f"{PANEL_ALPHA_ERR:g} deg) ===\n uniform: evenly spaced | global_qr: one QR layout for all airfoils | global_best: one "
          "layout for all, chosen one tap at a time on all training curves\n predicted: from the SHAPE of the new airfoil (Task A) | "
          "oracle / oracle_qr: the airfoil's own best taps from its own XFOIL curves (greedy / QR): NOT available in practice" +
          ("\n All within the hardware limits; *_free = the same without limits (the price of buildable layouts). Only airfoils\n"
           " and tap counts where every limited layout can be built are compared; 'airfoils' row = how many that is." if constrained else ""))
    cmp_ = res[res.compared | res.layout.isin(free_l)]
    cmp_ = cmp_[[(af, k) in complete for af, k in zip(cmp_.airfoil, cmp_.taps)]]
    for split in pd.unique(res.split):
        d = cmp_[cmp_.split == split]
        print(f"--- {split} ({res[res.split == split].airfoil.nunique()} airfoils)")
        tab = rmse(d, "cp_mse", ["layout", "taps"]).unstack("taps").reindex(order_l + free_l)
        tab.loc["airfoils"] = d[d.layout == "predicted"].groupby("taps").airfoil.nunique()
        print(tab.round(4).to_string())
    print(f"\n=== on 'test' with {REF['taps']} taps (same airfoils for every layout): CN and CM RMSE, and the Cp RMSE weighted by\n"
          " chord length ('Cp chord'). The plain Cp RMSE counts the 100 stored points equally, and they are packed near the\n"
          " nose (cosine spacing), so it is dominated by the first few % of the chord; the chord-weighted one is not ===")
    t16 = cmp_[(cmp_.split == "test") & (cmp_.taps == REF["taps"])]
    print(pd.DataFrame({"Cp": rmse(t16, "cp_mse", ["layout"]), "Cp chord": rmse(t16, "cpw_mse", ["layout"]),
                        "CN": rmse(t16, "cn_mse", ["layout"]), "CM": rmse(t16, "cm_mse", ["layout"])}).reindex(order_l + free_l).round(4).to_string())
    # ---- tap counts: predicted against actual (with the predicted layouts; NaN = cannot be built)
    act = res[res.layout == "predicted"]
    piv = lambda col: np.sqrt(act.pivot_table(index="airfoil", columns="taps", values=col).reindex(
        index=[names[a] for a in test_afs], columns=list(TAP_COUNTS)).to_numpy())
    print(f"\n=== taps needed per new airfoil, LINEAR rebuild ({len(test_afs)} test airfoils; counts tried {TAP_COUNTS}; run "
          "--placement-net for the network, which is the final answer) ===\n met = share of airfoils whose REAL error with that "
          "many predicted taps meets the target | too few = a count was given but the\n real error missed it (the risky case) | "
          f"the rest = 'more than {max(TAP_COUNTS)}' (or not buildable) | one fixed count = the same for every airfoil, chosen on "
          f"validation\n so that {PLACE_SAFE:.0%} of airfoils reach the target")
    print(count_table(piv("cpw_mse"), piv("cn_mse"), pe_cpw, pe_cn, safe_cpw, safe_cn, fixed).to_string())
    # ---- curves and plots of a few test airfoils (the actual predictions, not only scores)
    ref_k = REF["taps"]
    sc_v = scores_val[(method, setting)][0]
    ratios = []
    for i, a in enumerate(val_afs):
        taps = constrained_top(sc_v[i], ref_k, geoms[a])
        if taps is not None:
            ratios.append((split_of[a], layout_error(a, taps)[0] / np.sqrt((pr_gain(cov_r, taps, damping[ref_k])[1] ** 2).mean())))
    calib = max((float(np.quantile([r_ for g_, r_ in ratios if g_ == g], COVERAGE, method="higher")) for g in {g_ for g_, _ in ratios}),
                default=np.nan)
    shown = []
    for split in pd.unique(res.split):
        e16 = res[(res.split == split) & (res.layout == "predicted") & (res.taps == ref_k)].set_index("airfoil").cp_mse
        if len(e16):
            shown += [(split, e16.sort_values().index[int(q * (len(e16) - 1))]) for q in np.linspace(0.1, 0.9, PLACE_SHOW)]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
        print("[place] matplotlib not available: curves are written to the CSV only")
    for split, n in dict.fromkeys(shown):
        a = where[n]
        i = int(np.flatnonzero(test_afs == a)[0])
        taps = constrained_top(sc_test[i], ref_k, geoms[a])
        _, pred, sd = layout_error(a, taps)
        rows = rows_of[a]
        pick = rows[np.argsort(meta.alpha.to_numpy()[rows])][np.linspace(0, len(rows) - 1, 3).astype(int)]
        for r in pick:
            j = int(np.flatnonzero(rows == r)[0])
            for p in range(2 * NX):
                curves.append((n, split, float(meta.alpha.iloc[r]), float(meta.re.iloc[r]), "upper" if p < NX else "lower",
                               float(xg[p % NX]), float(ev[r, p]), float(pred[j, p]), float(calib * sd[p]), p in set(taps)))
        if plt is not None:
            fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
            try:
                yu, yl, _ = md.gna.read_airfoil(shape_path(n, source.get(n, "gen")))
                ax[0].plot(md.gna.XG, yu, "k-", md.gna.XG, yl, "k-", lw=1)
                tx = xg[taps % NX]
                ty = np.where(taps < NX, np.interp(tx, md.gna.XG, yu), np.interp(tx, md.gna.XG, yl))
                ax[0].plot(tx, ty, "ro", label=f"predicted taps ({ref_k})" + (f", >= {spacing:g} mm apart, >= {thick:g} mm thick"
                                                                              if constrained else ""))
                ax[0].set_aspect("equal")
                ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, frameon=False)
            except Exception:
                pass
            ax[0].set_title(f"{n} ({split})")
            for r, col in zip(pick, ("tab:blue", "tab:orange", "tab:green")):
                j = int(np.flatnonzero(rows == r)[0])
                for half, ls in ((slice(0, NX), "-"), (slice(NX, 2 * NX), "--")):
                    ax[1].plot(xg, ev[r, half], color=col, ls=ls, lw=1.5)
                    ax[1].plot(xg, pred[j, half], color=col, ls=ls, lw=0.8, marker=".", ms=3)
                    ax[1].fill_between(xg, pred[j, half] - calib * sd[half], pred[j, half] + calib * sd[half], color=col, alpha=0.12)
                ax[1].plot(xg[taps % NX], noisy[r, taps], "o", color=col, mfc="none")
                ax[1].plot([], [], color=col, label=f"alpha {meta.alpha.iloc[r]:g}, Re {meta.re.iloc[r]:g}")
            ax[1].invert_yaxis()
            ax[1].set_xlabel("x/c")
            ax[1].set_ylabel("Cp")
            ax[1].set_title("thick = XFOIL, thin with dots = predicted (band: calibrated range), circles = taps; "
                            "solid upper, dashed lower", fontsize=8)
            ax[1].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(PLACE_DIR / f"placement_{split}_{n}{'' if constrained else '_nolimits'}{PLACE_SUFFIX}.png", dpi=110)
            plt.close(fig)
    tag = scheme + ("" if constrained else "_nolimits")
    res.to_csv(PLACE_DIR / f"placement_results_{tag}{PLACE_SUFFIX}.csv", index=False)
    pd.DataFrame(curves, columns=["airfoil", "split", "alpha", "re", "surface", "x_c", "cp_xfoil", "cp_predicted",
                                 "range_plus_minus", "is_tap"]).to_csv(PLACE_DIR / f"placement_curves_{tag}{PLACE_SUFFIX}.csv", index=False)
    qw, qv, qrest = q_compress(train_q)
    eval_afs = np.r_[val_afs, test_afs]
    # ---- out-of-range check for --placement-for: how far validation airfoils are from their nearest training airfoil
    d_val = nearest_train(f_all[val_afs], f_train)[0]
    ood_q99 = float(np.quantile(d_val, 0.99)) if len(d_val) else np.nan
    d_test = pd.Series(nearest_train(f_all[test_afs], f_train)[0]).groupby(np.array([split_of[a] for a in test_afs])).apply(
        lambda d: float((d > ood_q99).mean()))
    print(f"[place] out-of-range check: 99% of validation airfoils lie within shape distance {ood_q99:.3f} of a training airfoil; "
          f"share of test airfoils beyond it: " + ", ".join(f"{k} {v:.0%}" for k, v in d_test.items()))
    np.savez(PLACE_DIR / f"placement_model_{tag}{PLACE_SUFFIX}.npz", f_train=f_train, train_scores=train_scores, method=method,
             q_w=qw, q_v=qv, q_rest=qrest, limits=np.array([chord, spacing, thick]),
             train_names=np.array([names[a] for a in train_af_ids]), eval_names=np.array([names[a] for a in eval_afs]),
             eval_scores=np.r_[sc_v, sc_test], eval_scores_free=np.r_[layout_model(method, setting, limits_on=False)(
                 f_all[val_afs], val_afs) if constrained else sc_v, sc_free if constrained else sc_test],
             global_best_scores=sc_global_best, eval_features=f_all[eval_afs],
             setting=setting, scale_mean=scale[0], scale_std=scale[1], scale_w=scale[2], w_cpw=w_cpw, safe_cpw=safe_cpw,
             w_cn=w_cn, safe_cn=safe_cn,
             mu=mu, m_r=m_r, cov_r=cov_r, damping=np.array([damping[k] for k in TAP_COUNTS]), calib=calib, xg=xg,
             tap_counts=np.array(TAP_COUNTS), ood_q99=ood_q99)
    print(f"\nsaved in {PLACE_DIR}: placement_results_{tag}{PLACE_SUFFIX}.csv, placement_curves_{tag}{PLACE_SUFFIX}.csv (x/c, XFOIL Cp, predicted Cp, "
          f"range for {len(dict.fromkeys(shown))} airfoils), {len(dict.fromkeys(shown)) if plt else 0} plots, "
          f"placement_model_{tag}{PLACE_SUFFIX}.npz; total time {time.time() - t0:.0f} s")


def apply_placement(path, scheme, limits=(CHORD_MM, TAP_SPACING_MM, MIN_THICKNESS_MM)):
    """--placement-for: a new shape file -> ranked tap positions (within the hardware limits), expected error per
    tap count, taps per target, and the positions in mm for drilling."""
    free = limits[1] <= 0 and limits[2] <= 0
    mpath = PLACE_DIR / f"placement_model_{scheme}{'_nolimits' if free else ''}{PLACE_SUFFIX}.npz"
    if not mpath.exists():
        raise SystemExit(f"{mpath} not found. Run  py ml_cohort.py --placement" +
                         (" --tap-spacing-mm 0 --min-thickness-mm 0" if free else "") + "  first.")
    m = np.load(mpath, allow_pickle=False)
    if not np.array_equal(m["tap_counts"], TAP_COUNTS):
        raise SystemExit("TAP_COUNTS changed since the placement model was made: run --placement again")
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. Give the path of an airfoil coordinate file (Selig or Lednicer layout).")
    xg = m["xg"]
    chord, spacing, thick = limits
    constrained = spacing > 0 or thick > 0
    geom = tap_geometry(path, chord, spacing, thick, xg) if constrained else None
    geo = shape_geometry(path, place_stations())
    x, y = read_contour(path)
    v0, v90 = panel_speeds(x, y, xg)
    a, b = panel_speeds(x, y, xg, 2 * PANELS)
    chk = np.radians([0.0, 5.0, 10.0])[:, None]
    c1, c2 = 1 - (np.cos(chk) * v0 + np.sin(chk) * v90) ** 2, 1 - (np.cos(chk) * a + np.sin(chk) * b) ** 2
    bad = np.array([not (np.isfinite(c1).all() and np.abs(c1 - c2).mean() <= PANEL_CHECK_TOL)])
    f, _ = feature_matrix(geo[None], v0[None], v90[None], bad, scale=(m["scale_mean"], m["scale_std"], m["scale_w"]))
    method, setting = str(m["method"]), m["setting"].item()
    setting = float(setting) if method == "linear" else int(setting)
    if method == "statistics":
        damp = dict(zip(TAP_COUNTS, m["damping"]))
        damping_of = lambda k: damp[min(TAP_COUNTS, key=lambda c: (abs(c - k), c))]
        wt = fit_layout_model("nearest", setting, m["f_train"], np.eye(len(m["f_train"])))(f)[0]
        q = q_mix(wt, m["q_w"], m["q_v"], m["q_rest"])
        sc = ranking_scores(*greedy_ranking(q, m["cov_r"], damping_of, *force_weights(xg), geom))
    else:
        sc = fit_layout_model(method, setting, m["f_train"], m["train_scores"])(f)[0]
    n_fit = max_taps(geom)
    best = None                                              # the longest buildable list, in score order
    for k in range(min(n_fit, len(CAND)), 0, -1):
        best = constrained_top(sc, k, geom)
        if best is not None:
            break
    if best is None:
        raise SystemExit(f"no tap fits on {path.name} within the limits (thickness >= {thick:g} mm on a {chord:g} mm chord)")
    pos_of = {c: j for j, c in enumerate(CAND)}
    ranking = np.array(sorted(best, key=lambda c: -sc[pos_of[c]]))           # buildable positions, best first
    netp = PLACE_DIR / "none"                                # the network's count model: newest version made with THESE tap counts
    for v in (NET_VERSION, "v1"):
        p_ = PLACE_DIR / f"placement_net_{scheme}{'_nolimits' if free else ''}{NET_FILES[v]}.npz"
        if p_.exists():
            with np.load(p_) as z_:
                same = "tap_counts" in z_.files and np.array_equal(z_["tap_counts"], TAP_COUNTS)
            if same:
                netp = p_
                break
            print(f"(skipped {p_.name}: made with other tap counts; run --placement-net again for a network count model)")
    cm_ = np.load(netp) if netp.exists() else m
    if netp.exists():
        print(f"(count model from {netp.name})")
    if cm_ is not m and tuple(cm_["limits"]) != tuple(m["limits"]):
        print(f"NOTE: {netp.name} was made with other limits than {mpath.name}; run --placement-net again. Using the linear rebuild.")
        cm_ = m
    x1 = np.r_[f[0], 1.0]
    fits = np.asarray(TAP_COUNTS) <= len(ranking)          # that many taps fit
    pe_cpw, pe_cn = np.where(fits, np.exp(x1 @ cm_["w_cpw"]), np.nan), np.where(fits, np.exp(x1 @ cm_["w_cn"]), np.nan)
    up_cpw, up_cn = pe_cpw * np.exp(cm_["safe_cpw"]), pe_cn * np.exp(cm_["safe_cn"])
    print(f"=== tap placement for {path.name} (model from the '{scheme}' split; panel solution "
          f"{'UNRELIABLE for this shape' if bad[0] else 'reliable'}) ===")
    print("hardware limits: " + (f"chord {chord:g} mm, taps >= {spacing:g} mm apart along the surface, only where >= {thick:g} mm "
                                 f"thick; {len(ranking)} taps fit at most in this order" if constrained else "none"))
    if constrained and tuple(m["limits"]) != (chord, spacing, thick):
        print(f"NOTE: the placement model was trained with limits {tuple(m['limits'])}; the expected errors are for those")
    print("expected errors from: " + ("the NETWORK (--placement-net)" if cm_ is not m else
                                      "the LINEAR rebuild (run --placement-net for the network's, which are lower)"))
    if "ood_q99" in m.files:
        d_new, j_new = nearest_train(f, m["f_train"])
        near_name = str(m["train_names"][j_new[0]])
        print(f"most similar training airfoil: {near_name} (shape distance {d_new[0]:.3f}; 99% of validation airfoils are within "
              f"{float(m['ood_q99']):.3f})")
        if d_new[0] > float(m["ood_q99"]):
            print(f"WARNING: {path.name} is further from every training airfoil than 99% of the validation airfoils. The model "
                  "has not learned shapes like it: the expected errors and tap counts below may be too optimistic, and the "
                  "positions less reliable. Check the result on this airfoil before drilling.")
    else:
        print(f"NOTE: {mpath.name} has no out-of-range data (made by an older version); run --placement again to get the check")
    print(pd.DataFrame({"taps": TAP_COUNTS, "expected Cp chord": pe_cpw.round(4), f"upper ({PLACE_SAFE:.0%})": up_cpw.round(4),
                        "expected CN": pe_cn.round(4), f"upper ({PLACE_SAFE:.0%}) ": up_cn.round(4)}).to_string(index=False, na_rep="does not fit"))
    rises, big, best_i = [], [], None                        # does the expected error fall with every added tap count?
    for i in range(len(TAP_COUNTS)):
        if not np.isfinite(pe_cpw[i]):
            continue
        if best_i is not None and pe_cpw[i] > pe_cpw[best_i]:
            rises.append(TAP_COUNTS[i])
            if pe_cpw[i] - pe_cpw[best_i] > up_cpw[best_i] - pe_cpw[best_i]:
                big.append(TAP_COUNTS[i])
        if best_i is None or pe_cpw[i] <= pe_cpw[best_i]:
            best_i = i
    if rises:
        print(f"note: with {', '.join(map(str, rises))} taps the expected Cp chord error is above that of a smaller count "
              "(each count has its own fitted estimate).\n " +
              (f"At {', '.join(map(str, big))} taps the rise is LARGER than the scatter (the gap to the upper bound): more taps did "
               "not help this kind of airfoil in the tests; use the fewest taps that meet the target." if big else
               "Every rise is smaller than the scatter (the gap to the upper bound): no real loss."))
    say = lambda k: f"{k} taps" if k else f"more than {max(TAP_COUNTS)} (not reached with {max(TAP_COUNTS)} buildable taps)"
    with np.errstate(invalid="ignore"):
        for t in PLACE_TARGETS:
            print(f"Cp chord <= {t}: expected {say(min_taps(pe_cpw, t))}; by the upper bound {say(min_taps(up_cpw, t))}")
        main_pt = np.where((pe_cpw <= PLACE_MAIN) & (pe_cn <= PLACE_TARGET_CN), 0.0, np.inf)
        main_up = np.where((up_cpw <= PLACE_MAIN) & (up_cn <= PLACE_TARGET_CN), 0.0, np.inf)
    print(f"MAIN target (Cp chord <= {PLACE_MAIN} and CN <= {PLACE_TARGET_CN}): expected {say(min_taps(main_pt, 0.5))}; "
          f"by the upper bound {say(min_taps(main_up, 0.5))}")
    # the same question on REAL wind-tunnel data (aspire_test.py), when that check has been run for these networks
    ver = None if not netp.exists() else NET_VERSION if netp.name.endswith(f"{NET_FILES[NET_VERSION]}.npz") else "v1"
    cal = PLACE_DIR / f"aspire_calib_{scheme}{'_nolimits' if free else ''}{NET_FILES.get(ver, '')}.npz" if ver else None
    if cal is not None and cal.exists() and "sweep_taps" in np.load(cal).files:
        z_ = np.load(cal)
        print(f"ON REAL WIND-TUNNEL DATA ({cal.name}, made {z_['made']}; {len(z_['airfoils'])} airfoils, RANDOM layouts, so an "
              "UPPER bound - placed taps need fewer): ")
        for t, sh in zip(z_["sweep_targets"], z_["sweep_share"]):
            k90 = z_["sweep_taps"][sh >= 0.9]
            krm = z_["sweep_taps"][z_["sweep_net"] <= t]
            print(f"  Cp chord <= {t:g}: met on average from {int(krm.min()) if len(krm) else 'none of the'} taps; in 90% of "
                  f"layouts from {int(k90.min()) if len(k90) else 'none of the'} taps")
        print(f"  error band on real data: {'band = ' + format(float(z_['param']), '.2f') + ' x network spread' if str(z_['form']) == 'scale' else 'band = sqrt((' + format(float(z_['k_xfoil']), '.2f') + ' x spread)^2 + ' + format(float(z_['param']), '.3f') + '^2)'}"
              f" (holds in {float(z_['holds_loao_airfoils']):.0%} of layouts, averaged over airfoils left out one at a time)" +
              (f"; suspect data left out: {', '.join(z_['suspect'])}" if len(z_["suspect"]) else ""))
    elif cal is not None:
        print(f"(no real-data check yet for these networks: run  py aspire_test.py  to make {cal.name})")
    yu, yl, _ = md.gna.read_airfoil(path)
    su = np.r_[0.0, np.cumsum(np.hypot(np.diff(md.gna.XG), np.diff(yu)))]
    sl = np.r_[0.0, np.cumsum(np.hypot(np.diff(md.gna.XG), np.diff(yl)))]
    xr = xg[ranking % NX]
    out = pd.DataFrame({"rank": np.arange(1, len(ranking) + 1), "surface": np.where(ranking < NX, "upper", "lower"),
                        "x_c": xr.round(5), "x_mm": (xr * chord).round(2),
                        "along_surface_from_LE_mm": (np.where(ranking < NX, np.interp(xr, md.gna.XG, su),
                                                              np.interp(xr, md.gna.XG, sl)) * chord).round(2),
                        "thickness_there_mm": (np.interp(xr, md.gna.XG, yu - yl) * chord).round(2)})
    PLACE_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"new_{path.stem}{'_nolimits' if free else ''}"
    out.to_csv(PLACE_DIR / f"{stem}_taps.csv", index=False)
    print(f"\nfirst {REF['taps']} positions (use the first k of the list for k taps):")
    print(out.head(REF["taps"]).to_string(index=False))
    print(f"saved: {PLACE_DIR / f'{stem}_taps.csv'} (all {len(ranking)} buildable positions, best first)")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        k = min(REF["taps"], len(ranking))
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(md.gna.XG, yu, "k-", md.gna.XG, yl, "k-", lw=1)
        for rnk, t in enumerate(ranking[:k], 1):
            tx = xg[t % NX]
            ty = np.interp(tx, md.gna.XG, yu if t < NX else yl)
            ax.plot(tx, ty, "ro")
            ax.annotate(str(rnk), (tx, ty), textcoords="offset points", xytext=(0, 6 if t < NX else -12), ha="center", fontsize=7)
        ax.set_aspect("equal")
        ax.set_title(f"{path.stem}: first {k} tap positions (numbers = rank; use the first k for k taps)" +
                     (f"; >= {spacing:g} mm apart, >= {thick:g} mm thick, chord {chord:g} mm" if constrained else "; no hardware limits"), fontsize=9)
        fig.tight_layout()
        fig.savefig(PLACE_DIR / f"{stem}_taps.png", dpi=120)
        plt.close(fig)
        print(f"saved: {PLACE_DIR / f'{stem}_taps.png'}")
    except Exception as e:
        print(f"[place] no plot ({type(e).__name__})")
    print("NOTE: these are expectations from simulated (XFOIL) data at the training conditions "
          f"(Re 1e5 to 5e5, noise {REF['noise']}, angle error {PANEL_ALPHA_ERR:g} deg), not a guarantee for the tunnel.")


# =====================================================================================================
# 6c. ONE NETWORK FOR ANY TAP LAYOUT (--placement-net) - WHY: Task A chooses a different layout for every airfoil, and
#     training a network per layout takes hours. This physics + network model takes the 96 candidate positions with a
#     yes/no flag for "a tap is here", so ONE trained model rebuilds the curve from any layout: the layouts Task A
#     predicts are scored with the network itself, and the tap-count model learns from those network errors.
#     Physics inside: (1) ANGLE FIT: the angle at which the panel curve best matches the taps is searched within
#     NET_FIT_RANGE of the given angle; the panel curve at that angle is the starting curve, so the nose suction peak
#     comes from the physics even where no tap can be drilled. (2) the network adds only the viscous correction.
#     (3) training rules: Kutta (both surfaces meet at the trailing edge), Cp <= 1 (Bernoulli) and STAGNATION (the
#     curve reaches the stagnation value near 1), each only beyond the range the XFOIL curves themselves show.
#     Training layouts: NET_OWN_SHARE of the rows use their airfoil's own best layout from Task A (any tap count),
#     the rest a random layout, so the network meets the kind of layouts Task A gives and stays general.
#     Training error: Cp error weighted by chord length (the main target of Task A).
# =====================================================================================================
NET_VERSION = "v2"                                 # networks trained by this script are saved as placement_net_<split>_v2.*;
NET_FILES = {"v1": "", "v2": "_v2",                # v1 = the networks of 30 Nov 2026 (no Re input), kept and still readable
             "v2ft": "_v2ft", "v2nc": "_v2nc", "v2ncft": "_v2ncft"}   # made FROM saved networks (5 Dec 2026), see NET_DERIVED
NET_DERIVED = {"v2ft": "v2", "v2nc": "v2", "v2ncft": "v2nc"}   # version -> the version it was made from: v2nc by
                                                   # --placement-net-ncrit, v2ft and v2ncft by  py aspire_test.py --finetune
NET_FIT_RANGE = 8.0                                # deg: angle fit searched within +-this of the given angle (v1: 6; real
                                                   # ASPIRE data showed offsets of 0.5-4.4 deg, so 8 leaves room)
NET_FIT_RANGE_V1 = 6.0                             # the range the v1 networks were trained with (used when they are loaded)
NET_NOISE = 0.03                                   # tap noise while TRAINING the network (v1: 0.02; measured ASPIRE scatter
                                                   # 0.007-0.042). Scoring still uses REF['noise'], so v1 and v2 compare.
NET_ALPHA_ERR = 2.5                                # deg: error of the given angle while TRAINING the network (v1: 1.0;
                                                   # real data: the effective angle is 0.5-4.4 deg off). Scoring keeps 1.0.
NET_W_EQUAL = 0.5                                  # training error weights: this share 'every point equal', the rest
                                                   # chord-fair (v1: all chord-fair, which gave the nose almost no weight)
NET_USE_RE = True                                  # log10(Re) is a network input (v1: no)
NET_MAX_PASSES = 100                               # pass limit of --placement-net (v1: 60; all five were still improving)
NET_FIT_STEP = 0.25                                # deg: step of that search
NET_OWN_SHARE = 0.5                                # share of training rows that use their airfoil's own Task A layout
NET_W_STAG = 1.0                                   # weight of the stagnation rule
NET_RULE_QUANTILE = 0.01                           # the stagnation rule acts only below this quantile of the curves' maxima
NET_EVAL_KS = (8, 16)
BASE_METHODS = ("network", "physics_start", "gappy_pod", "ridge")   # compared on the same airfoils, rows, taps and readings
BASE_BOOT = 2000                                   # bootstrap draws (over test airfoils) for the paired comparison
HARD_LIMITS = True                                 # every network prediction: Cp never above 1, one Cp at the trailing edge
NCRIT_DATA = 9.0                                   # Ncrit of the XFOIL files the v1 and v2 networks were trained on
                                                   # (xfoil_core.DEFAULT_NCRIT; the files hold an 'ncrit' column)
NCRIT_KEEP = 3                                     # --placement-net-ncrit: the first 3 saved networks are kept unchanged;
                                                   # the others (the 4th and 5th) continue on the other-Ncrit files
NCRIT_LR = 3e-4                                    # their starting step size (the v2 networks started at MLP_LR = 1e-3)
NCRIT_MAX_PASSES = 30                              # pass limit of --placement-net-ncrit (option --passes); the
                                                   # validation airfoils of the other-Ncrit files decide when it stops                              # tap counts at which the comparison layouts are also scored


def net_parts(torch, dev, v0, v90, bad, mu, out_scale, alpha_ms, re_ms=None, fit_range=NET_FIT_RANGE):
    """Tensors and the input builder shared by training and use. -> inputs(readings 100, mask 96, airfoil index,
    given angle, log10 Re) -> (network input, starting curve, fitted angle). re_ms: (mean, std) of log10 Re of the
    training rows, or None for networks without the Re input (v1; log10 Re is then ignored). fit_range: the angle-fit
    range the networks were trained with (v1: 6 deg)."""
    t_v0, t_v90 = (torch.as_tensor(v, dtype=torch.float32, device=dev) for v in (v0, v90))
    t_bad = torch.as_tensor(bad, dtype=torch.bool, device=dev)
    t_mu = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    t_cand = torch.as_tensor(CAND, dtype=torch.long, device=dev)
    offs = torch.arange(-fit_range, fit_range + 1e-9, NET_FIT_STEP, dtype=torch.float32, device=dev)

    def cp_at(af, ang_deg, cols=None):                       # panel Cp of airfoils af at angles (rows x angles x points)
        a = torch.deg2rad(ang_deg).unsqueeze(-1)
        v0_, v90_ = (t[af] if cols is None else t[af][:, cols] for t in (t_v0, t_v90))
        return torch.clamp(1 - (torch.cos(a) * v0_.unsqueeze(1) + torch.sin(a) * v90_.unsqueeze(1)) ** 2, PANEL_CP_MIN, 1.0)

    def inputs(readings, mask, af, alpha, lre=None):
        y = readings[:, t_cand]
        cand = cp_at(af, alpha.unsqueeze(1) + offs, t_cand)                       # rows x angles x 96
        miss = ((cand - y.unsqueeze(1)) ** 2 * mask.unsqueeze(1)).sum(-1)         # misfit at the taps
        fit = alpha + offs[miss.argmin(dim=1)]
        fit = torch.where(t_bad[af], alpha, fit)
        base = cp_at(af, fit.unsqueeze(1))[:, 0]
        base = torch.where(t_bad[af].unsqueeze(1), t_mu, base)
        r = torch.where(mask, (y - base[:, t_cand]) / out_scale, torch.zeros_like(y))
        parts = [r, mask.float(), (base - t_mu) / out_scale, ((alpha - alpha_ms[0]) / alpha_ms[1]).unsqueeze(1),
                 ((fit - alpha) / fit_range).unsqueeze(1), t_bad[af].float().unsqueeze(1)]
        if re_ms is not None:
            if lre is None:
                raise ValueError("these networks take log10 Re as an input; none was given")
            parts.append(((lre - re_ms[0]) / re_ms[1]).unsqueeze(1))
        return torch.cat(parts, dim=1), base, fit
    return inputs


def net_build(torch, hidden=MLP_HIDDEN, use_re=False):
    sizes = (2 * len(CAND) + 2 * NX + 3 + int(use_re),) + tuple(hidden)
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
    return torch.nn.Sequential(*layers, torch.nn.Linear(sizes[-1], 2 * NX))


def net_loss_fn(torch, dev, net, inputs, own_masks, out_scale, w_train, rules, noise=NET_NOISE, alpha_err=NET_ALPHA_ERR,
                own_share=NET_OWN_SHARE, use_re=False):
    """The training error of one batch of XFOIL rows for the network net, as net_train uses it (also used by
    aspire_test.py --finetune, so continued training sees the XFOIL rows exactly as the first training did): random tap
    layouts (own_share of them the airfoil's own Task A layout where it can be built), tap noise, an error on the given
    angle, the weighted Cp error and the three physics rules. rows, own_masks, w_train, rules: as in net_train.
    -> (batch_loss(rows), the point weights as a tensor)."""
    t_w = torch.as_tensor(w_train / np.mean(w_train), dtype=torch.float32, device=dev)   # mean weight 1
    t_counts = torch.as_tensor(TAP_COUNTS, device=dev)
    t_own = torch.as_tensor(own_masks, device=dev)
    kutta_tol, cpmax_tol, stag_tol = rules
    nc, nk = 2 * NX, len(TAP_COUNTS)

    def batch_loss(rows):
        cp, af, ti = rows[:, :nc], rows[:, nc].long(), rows[:, nc + 2].long()
        b = len(rows)
        alpha = rows[:, nc + 1] + alpha_err * torch.randn(b, device=dev)
        kk = torch.randint(0, nk, (b,), device=dev)
        keys = torch.rand(b, len(CAND), device=dev)
        th = keys.sort(dim=1).values.gather(1, (t_counts[kk] - 1).unsqueeze(1))
        mask = keys <= th                                                        # random layouts
        own = t_own[ti.clamp(min=0), kk]
        use_own = (torch.rand(b, device=dev) < own_share) & (ti >= 0) & own.any(dim=1)
        mask = torch.where(use_own.unsqueeze(1), own, mask)
        x, base, _ = inputs(cp + noise * torch.randn_like(cp), mask, af, alpha, rows[:, nc + 3] if use_re else None)
        pred = base + out_scale * net(x)
        loss = ((((pred - cp) / out_scale) ** 2) * t_w).mean()
        te = torch.relu((pred[:, NX - 1] - pred[:, 2 * NX - 1]).abs() - kutta_tol) / out_scale
        top = torch.relu(pred - cpmax_tol) / out_scale
        stag = torch.relu(stag_tol - pred.max(dim=1).values) / out_scale
        return loss + PANEL_W_KUTTA * (te ** 2).mean() + PANEL_W_CPMAX * (top ** 2).mean() + NET_W_STAG * (stag ** 2).mean()
    return batch_loss, t_w


def net_train(torch, dev, t_rows, inputs, own_masks, mu, out_scale, w_train, rules, val, seed, log="", noise=NET_NOISE,
              hidden=MLP_HIDDEN, batch=MLP_BATCH, lr=MLP_LR, max_passes=NET_MAX_PASSES, patience=MLP_PATIENCE,
              alpha_err=NET_ALPHA_ERR, own_share=NET_OWN_SHARE, ckpt=None, key=None, use_re=False, init=None):
    """Train ONE any-layout network. t_rows: [Cp (100), airfoil index, angle, training-airfoil index (-1 = none)
    (, log10 Re if use_re)]. w_train: weight of each of the 100 points in the training error (made mean 1 here).
    own_masks: training airfoils x len(TAP_COUNTS) x 96, their own Task A layouts (all False = cannot be built).
    rules: (Kutta tolerance, Cp maximum tolerance, stagnation tolerance). val: (readings, masks, airfoil index, given
    angle, true curves(, log10 Re)) of the validation rows. ckpt, key: the training state is saved after every pass and an
    interrupted run continues from there (see fit_network). init: weights (a state_dict) to START from instead of random
    ones (--placement-net-ncrit continues saved networks). -> (network, record)."""
    torch.manual_seed(1000 * SEED + seed)
    net = net_build(torch, hidden, use_re).to(dev)
    if init is not None:
        net.load_state_dict(init)
    batch_loss, t_w = net_loss_fn(torch, dev, net, inputs, own_masks, out_scale, w_train, rules, noise, alpha_err, own_share,
                                  use_re)

    vy, vm, vaf, va, vt = val[:5]
    vre = val[5] if len(val) > 5 else None

    def val_error():
        out = []
        for i in range(0, len(vy), 8192):
            x, base, _ = inputs(vy[i:i + 8192], vm[i:i + 8192], vaf[i:i + 8192], va[i:i + 8192],
                                None if vre is None else vre[i:i + 8192])
            out.append(base + out_scale * net(x))
        return ((((torch.cat(out) - vt) ** 2) * t_w).mean())
    rec = fit_network(torch, net, t_rows, batch_loss, val_error, log, batch, lr, max_passes, patience, ckpt=ckpt, key=key)
    return net, rec


def hard_limits(p):
    """The exact physics rules applied to network predictions (on a copy): Cp is never above 1 (Bernoulli: Cp = 1 at the
    stagnation point and lower everywhere else), and the upper and lower surfaces end with one Cp at the trailing edge
    (their average). The training rules only push towards these; here they hold exactly."""
    p = np.minimum(p, 1.0)
    te = 0.5 * (p[:, NX - 1] + p[:, 2 * NX - 1])
    p[:, NX - 1], p[:, 2 * NX - 1] = te, te
    return p


def net_predict(torch, dev, nets, inputs, out_scale, readings, masks, af, alpha, chunk=8192, return_base=False,
                hard=HARD_LIMITS, lre=None):
    """-> (average curve of the networks, their spread per row, fitted angle[, physics start curve if return_base]).
    hard: apply hard_limits to the curve. lre: log10 Re per row (needed by networks with the Re input). All inputs are
    numpy arrays."""
    mean = np.empty((len(readings), 2 * NX), dtype=np.float32)
    start = np.empty((len(readings), 2 * NX), dtype=np.float32) if return_base else None
    spread, fit = np.empty(len(readings)), np.empty(len(readings))
    T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    for s in range(0, len(readings), chunk):
        sl = slice(s, s + chunk)
        with torch.no_grad():
            x, base, f = inputs(T(readings[sl]), T(masks[sl], torch.bool), T(af[sl], torch.long), T(alpha[sl]),
                                None if lre is None else T(lre[sl]))
            p = np.stack([n(x).cpu().numpy() for n in nets]).astype(np.float64) * out_scale
        b_ = base.cpu().numpy()
        mean[sl] = b_ + p.mean(axis=0)
        spread[sl] = np.sqrt(p.var(axis=0).mean(axis=1))
        fit[sl] = f.cpu().numpy()
        if return_base:
            start[sl] = b_
    if hard:
        mean = hard_limits(mean)
    return (mean, spread, fit, start) if return_base else (mean, spread, fit)


def net_pivot(d, col):
    """Rows of one layout -> RMS error per airfoil (rows) and tap count (columns, TAP_COUNTS; NaN = cannot be built)."""
    return np.sqrt(d.pivot_table(index="airfoil", columns="taps", values=col).reindex(columns=list(TAP_COUNTS)))


def net_count_report(res, feats, w_cpw, safe_cpw, w_cn, safe_cn):
    """The tap-count tables of the NETWORK rebuild: all test splits together, then each test split alone; and, per split,
    how often the real error stays within the predicted upper bound. res: the network results (one row per airfoil,
    layout and tap count); feats: shape features per airfoil name; w_*, safe_*: the count model."""
    p = res[res.layout == "predicted"]
    v = p[p.split.isin(VAL_SPLITS)]
    v_cpw = net_pivot(v, "cpw_mse")
    fixed = fixed_counts(v_cpw.to_numpy(), net_pivot(v, "cn_mse").reindex(index=v_cpw.index).to_numpy(),
                         v_cpw.index.map(dict(zip(v.airfoil, v.split))).to_numpy())
    first = ["test", "test_camber", "test_thick", "test_uiuc"]
    tests = [s_ for s_ in first if s_ in set(res.split)] + sorted(set(res.split) - set(first) - set(VAL_SPLITS))
    hold, ratio = {}, {}
    for title, d in [(f"ALL {len(tests)} TEST SPLITS TOGETHER ({', '.join(tests)})", p[~p.split.isin(VAL_SPLITS)])] + \
                    [(f"split '{s_}' only", p[p.split == s_]) for s_ in tests]:
        a_cpw = net_pivot(d, "cpw_mse")
        a_cn = net_pivot(d, "cn_mse").reindex(index=a_cpw.index)
        xt = np.c_[np.array([feats[n] for n in a_cpw.index]), np.ones(len(a_cpw))]
        pe_cpw, pe_cn = np.exp(xt @ w_cpw), np.exp(xt @ w_cn)
        print(f"\n=== taps needed per new airfoil, NETWORK rebuild: {title}: {len(a_cpw)} airfoils; counts tried {TAP_COUNTS} ===\n"
              " given a count = share of airfoils for which the model names a count (the rest: 'more than "
              f"{max(TAP_COUNTS)}') | mean taps of those = average count named\n met = share of ALL airfoils whose REAL error "
              "with that many predicted taps meets the target | too few = a count was named but the real error missed it (risky)\n"
              f" one fixed count = the same count for every airfoil, chosen on validation so that {PLACE_SAFE:.0%} of airfoils reach "
              "the target")
        print(count_table(a_cpw.to_numpy(), a_cn.to_numpy(), pe_cpw, pe_cn, safe_cpw, safe_cn, fixed).to_string())
        if title.startswith("split"):
            s_ = title.split("'")[1]
            with np.errstate(invalid="ignore"):
                fin = np.isfinite(a_cpw.to_numpy()) & np.isfinite(pe_cpw)
                inside = (a_cpw.to_numpy() <= pe_cpw * np.exp(safe_cpw)) & fin
                hold[s_] = pd.Series(inside.sum(0) / np.maximum(fin.sum(0), 1), index=list(TAP_COUNTS)).where(fin.sum(0) > 0)
                ratio[s_] = pd.Series(np.nanmedian(np.where(fin, a_cpw.to_numpy() / pe_cpw, np.nan), axis=0), index=list(TAP_COUNTS))
    print(f"\n=== is the count model right per split? Chord-fair Cp error of the predicted layouts, per tap count ===\n"
          f" (a) share of airfoils whose REAL error is within the model's upper bound (should be about {PLACE_SAFE:.0%})")
    print(pd.DataFrame(hold).T.round(2).to_string())
    print(" (b) median of REAL error / PREDICTED error (1 = right on average; above 1 = the model is too optimistic)")
    print(pd.DataFrame(ratio).T.round(2).to_string())


def run_placement_net_report(scheme, limits=(CHORD_MM, TAP_SPACING_MM, MIN_THICKNESS_MM), version=NET_VERSION):
    """--placement-net-report: the tap-count tables per test split, from the files --placement-net saved. Trains nothing,
    writes nothing."""
    tag = scheme + ("" if limits[1] > 0 or limits[2] > 0 else "_nolimits")
    ntag = tag + NET_FILES[version]
    if version == "v1":
        raise SystemExit("The v1 report was made with the old tap counts (4..33); its printed output of 30 Nov 2026 is the record. "
                         "To compare v1 with v2 on the same layouts, run  py ml_cohort.py --placement-net-rescore --net-version v1")
    files = [PLACE_DIR / f"placement_net_results_{ntag}.csv", PLACE_DIR / f"placement_model_{tag}{PLACE_SUFFIX}.npz", PLACE_DIR / f"placement_net_{ntag}.npz"]
    for f_ in files:
        if not f_.exists():
            raise SystemExit(f"{f_} not found. Run  py ml_cohort.py --placement  and then  py ml_cohort.py --placement-net  first.")
    print("=== tap-count report from saved files (nothing is trained or written) ===")
    for f_ in files:
        print(f"  {f_}  (saved {time.strftime('%Y-%m-%d %H:%M', time.localtime(f_.stat().st_mtime))})")
    if files[1].stat().st_mtime > files[2].stat().st_mtime:
        print(f"WARNING: {files[1].name} is newer than {files[2].name}: --placement was run again after --placement-net. "
              "Run --placement-net again for a consistent report.")
    res = pd.read_csv(files[0])
    m, c = np.load(files[1], allow_pickle=False), np.load(files[2], allow_pickle=False)
    if tuple(c["limits"]) != tuple(limits):
        raise SystemExit(f"{files[2].name} was made with limits {tuple(c['limits'])}; give the same limits as that run")
    net_count_report(res, dict(zip(m["eval_names"], m["eval_features"])), c["w_cpw"], c["safe_cpw"], c["w_cn"], c["safe_cn"])


def taps_mask(taps):
    m = np.zeros(len(CAND), dtype=bool)
    m[np.searchsorted(CAND, taps)] = True
    return m


CHORD_REGIONS = (0.0, 0.05, 0.25, 0.60, 0.90, 1.0001)       # x/c edges of the chord regions in the diagnosis tables
REGION_NAMES = ("0-5%", "5-25%", "25-60%", "60-90%", "90-100%")
NET_DIAG_KS = (REF["taps"], max(TAP_COUNTS))                 # tap counts compared in the 'more taps' diagnosis
DIAG_SPLITS = ("val", "val_uiuc", "test", "test_camber", "test_thick", "test_uiuc")


def net_setup(scheme, limits, what, version=NET_VERSION, paths=None):
    """The start shared by --placement-net, --placement-net-rescore and --placement-net-ncrit: the Task A model file, the
    XFOIL data (paths: as in load; default the Ncrit 9 files), the panel solutions, the hardware geometry and the
    evaluation rows (given angle and noisy readings exactly as in --placement)."""
    chord, spacing, thick = limits
    c = SimpleNamespace(constrained=spacing > 0 or thick > 0, limits=limits)
    c.tag = scheme + ("" if c.constrained else "_nolimits")
    c.version = version
    c.ntag = c.tag + NET_FILES[version]                     # network files: placement_net_<split>[_nolimits][_v2]
    c.mpath = PLACE_DIR / f"placement_model_{c.tag}{PLACE_SUFFIX}.npz"        # Task A of the current TAP_COUNTS
    if not c.mpath.exists():
        raise SystemExit(f"{c.mpath} not found. Run  py ml_cohort.py --placement" +
                         ("" if c.constrained else " --tap-spacing-mm 0 --min-thickness-mm 0") + "  first (same limits).")
    c.m = np.load(c.mpath, allow_pickle=False)
    if "train_names" not in c.m.files:
        raise SystemExit(f"{c.mpath} was made by an older version of this script; run --placement again first")
    if tuple(c.m["limits"]) != tuple(limits) or not np.array_equal(c.m["tap_counts"], TAP_COUNTS):
        raise SystemExit(f"{c.mpath} was made with limits {tuple(c.m['limits'])} and tap counts {tuple(c.m['tap_counts'])}; run "
                         "--placement again with the same limits")
    print(f"=== {what} (split '{scheme}'); limits as in {c.mpath.name}: " +
          (f"chord {chord:g} mm, >= {spacing:g} mm apart, >= {thick:g} mm thick ===" if c.constrained else "none ==="))
    c.torch, c.dev = load_torch()
    c.train, c.ev, c.meta, c.xg, c.train_rows = load(scheme, rows=True, paths=paths)
    c.names = sorted(set(c.train_rows.airfoil) | set(c.meta.airfoil))
    c.v0, c.v90, c.bad = panel_table(c.names, c.xg)
    c.where = {n: i for i, n in enumerate(c.names)}
    sp = pd.read_csv(md.SPLITS_CSV, usecols=["airfoil", "source"])
    c.source = dict(zip(sp.airfoil, sp.source))
    geom_of = {}

    def geom(n):
        if not c.constrained:
            return None
        if n not in geom_of:
            try:
                geom_of[n] = tap_geometry(shape_path(n, c.source.get(n, "gen")), chord, spacing, thick, c.xg)
            except Exception:
                geom_of[n] = (np.zeros(len(CAND), dtype=bool), np.zeros(len(CAND)), float(spacing))
        return geom_of[n]
    c.geom = geom
    c.ev_af = c.meta.airfoil.map(c.where).to_numpy()
    c.alpha_given = (c.meta.alpha.to_numpy() + PANEL_ALPHA_ERR * np.random.default_rng([SEED, 60]).standard_normal(len(c.meta))
                     ).astype(np.float32)
    c.noisy = c.ev + REF["noise"] * np.random.default_rng([SEED, 62]).standard_normal(c.ev.shape).astype(np.float32)
    c.lre = np.log10(c.meta.re.to_numpy(np.float64)).astype(np.float32)
    c.true_int = force_integrals(c.ev, c.xg)
    c.rows_of = {k: np.flatnonzero(c.ev_af == k) for k in np.unique(c.ev_af)}
    c.split_of = dict(zip(c.ev_af, c.meta.split))
    c.eidx = {n: i for i, n in enumerate(c.m["eval_names"])}
    return c


def net_rules(train):
    """Tolerances of the three physics rules, from the XFOIL training curves: (trailing-edge difference, largest Cp,
    stagnation: smallest 'largest Cp')."""
    te = np.abs(train[:, NX - 1].astype(np.float64) - train[:, 2 * NX - 1])
    tops = train.max(axis=1)
    return (float(np.quantile(te, PANEL_RULE_QUANTILE)), float(np.quantile(tops, PANEL_RULE_QUANTILE)),
            float(np.quantile(tops, NET_RULE_QUANTILE)))


def linear_baselines(c, jobs, w_chord, stats):
    """Stage 1 baselines: gappy POD (Everson & Sirovich 1995) and the conditional-Gaussian / ridge estimate, on EXACTLY
    the network's jobs: the same airfoils, rows, tap positions and noisy readings (c.noisy). Their setting (POD rank r,
    ridge damping) is chosen per (layout, tap count) on the VALIDATION airfoils only, as in the cohort run; test airfoils
    never choose anything. -> list of (airfoil, split, taps, layout, method, setting, rows, cpw_mse, cn_mse, cm_mse)."""
    mu, cov, modes = stats
    grid = {"gappy_pod": lambda k: [r for r in POD_RANKS if r <= k], "ridge": lambda k: list(RIDGE_GRID)}
    mat = {"gappy_pod": lambda s_, t: gappy_pod_matrix(modes, t, s_), "ridge": lambda s_, t: ridge_matrix(cov, t, s_)}
    val = [j for j in jobs if c.split_of[j[0]] in VAL_SPLITS]
    chosen, out = {}, []
    for meth in mat:
        sums = {}
        for a, name, k, taps in val:
            r = c.rows_of[a]
            y, t = c.noisy[r][:, taps], c.ev[r]
            for s_ in grid[meth](k):
                e = float((((linear_predict(mu, mat[meth](s_, taps), taps, y) - t) ** 2) @ w_chord).sum())
                acc = sums.setdefault((name, k, s_), [0.0, 0])
                acc[0] += e
                acc[1] += len(r)
        for (name, k, s_), (e, n) in sums.items():
            if (meth, name, k) not in chosen or e / n < chosen[(meth, name, k)][1]:
                chosen[(meth, name, k)] = (s_, e / n)
        for a, name, k, taps in jobs:
            if (meth, name, k) not in chosen:            # no validation airfoil had this layout: not scored, and said so
                continue
            s_ = chosen[(meth, name, k)][0]
            r = c.rows_of[a]
            pred = linear_predict(mu, mat[meth](s_, taps), taps, c.noisy[r][:, taps])
            cn, cm = force_integrals(pred, c.xg)
            out.append((c.names[a], c.split_of[a], k, name, meth, s_, len(r), float(((((pred - c.ev[r]) ** 2) @ w_chord)).mean()),
                        float(((cn - c.true_int[0][r]) ** 2).mean()), float(((cm - c.true_int[1][r]) ** 2).mean())))
    missing = sorted({(name, k) for _, name, k, _ in jobs} - {(n_, k_) for (_, n_, k_) in chosen})
    if missing:
        print(f"[baselines] no validation airfoil had these (layout, taps), so gappy POD and ridge were NOT scored there: {missing}")
    return out


def paired_table(mt, layouts, ks, seed_key):
    """Network minus each baseline, per TEST airfoil (each airfoil weighted equally; chord-fair Cp RMSE of the airfoil
    over its rows), mean and 95% bootstrap interval over airfoils (BASE_BOOT draws). Negative = network better. A
    difference whose interval does not contain 0 is called significant."""
    rows = []
    t_ = mt[~mt.split.isin(VAL_SPLITS)]
    for (split, layout, k), d in t_[t_.layout.isin(layouts) & t_.taps.isin(ks)].groupby(["split", "layout", "taps"]):
        e = d.assign(rmse=np.sqrt(d.cpw_mse)).pivot_table(index="airfoil", columns="method", values="rmse", aggfunc="first")
        if "network" not in e:
            continue
        for meth in [m_ for m_ in BASE_METHODS[1:] if m_ in e]:
            diff = (e["network"] - e[meth]).dropna().to_numpy()
            if not len(diff):
                continue
            rng = np.random.default_rng([SEED, 70, seed_key, len(diff)])
            boot = diff[rng.integers(0, len(diff), (BASE_BOOT, len(diff)))].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append((split, layout, k, meth, len(diff), float(diff.mean()), float(lo), float(hi),
                         float((diff < 0).mean()), "yes" if hi < 0 or lo > 0 else "no"))
    return pd.DataFrame(rows, columns=["split", "layout", "taps", "baseline", "airfoils", "network_minus_baseline",
                                       "ci95_low", "ci95_high", "share_network_better", "significant"])


def net_evaluate(c, nets, inputs, out_scale, rules, suffix=""):
    """Score the networks on every validation and test airfoil: the tables, the diagnosis tables, the error range, the
    tap-count model, plots and files (names end in suffix). -> dict with the calibration factor, the count model and the
    names of the files written."""
    torch, dev, m, xg, meta, ev, noisy = c.torch, c.dev, c.m, c.xg, c.meta, c.ev, c.noisy
    w_chord = chord_weights(xg)
    alpha_true, band = meta.alpha.to_numpy(), meta.band.to_numpy()
    stats = train_statistics(c.train)[:3]                    # mean, covariance, POD modes of the TRAINING curves (baselines)
    qr_scores = {}                                           # pivoted-QR placement on the first k POD modes (Manohar et al. 2018)
    for k in NET_EVAL_KS:
        _, _, piv = qr(stats[2][CAND][:, :k].T, pivoting=True, mode="economic")
        qr_scores[k] = ranking_scores(CAND[piv])
    jobs = []                                                # (airfoil index, layout name, k, taps)
    sc_gb = m["global_best_scores"]
    for n in m["eval_names"]:
        if n not in c.where or c.where[n] not in c.rows_of:
            continue
        a, g_ = c.where[n], c.geom(n)
        for k in TAP_COUNTS:
            lay = [("predicted", constrained_top(m["eval_scores"][c.eidx[n]], k, g_))]
            if k in NET_EVAL_KS:
                lay += [("uniform", uniform_layout(k, g_)), ("global_best", constrained_top(sc_gb, k, g_)),
                        ("qr", constrained_top(qr_scores[k], k, g_))]
                if c.constrained:
                    lay += [("predicted_free", top_taps(m["eval_scores_free"][c.eidx[n]], k))]
            jobs += [(a, name, k, taps) for name, taps in lay if taps is not None]
    # ---- diagnosis, step 0: on VALIDATION airfoils with 16 predicted taps, how far the tap readings usually are from the
    #      physics start curve at each candidate position (99th percentile): the range the network has seen
    vj = [(a, t) for a, name, k, t in jobs if name == "predicted" and k == REF["taps"] and c.split_of[a] in VAL_SPLITS]
    thr = np.full(len(CAND), np.inf)
    if vj:
        r_v = np.concatenate([c.rows_of[a] for a, _ in vj])
        mk_v = np.concatenate([np.repeat(taps_mask(t)[None], len(c.rows_of[a]), 0) for a, t in vj])
        _, _, _, base_v = net_predict(torch, dev, nets, inputs, out_scale, noisy[r_v], mk_v, c.ev_af[r_v], c.alpha_given[r_v],
                                      return_base=True, lre=c.lre[r_v])
        thr = np.quantile(np.abs(noisy[r_v][:, CAND] - base_v[:, CAND]), 0.99, axis=0)
    pt_region = np.digitize(xg, CHORD_REGIONS) - 1                       # region of each stored point (per surface)
    col_of = lambda q: (0 if q < NX else 1) * len(REGION_NAMES) + pt_region[q % NX]   # 10 columns: upper regions, lower regions
    cols_pt = np.array([col_of(q) for q in range(2 * NX)])
    acc = {}                                                             # (split, k) -> diagnosis sums
    diag16 = []                                                          # per row with 16 predicted taps
    blines = []                                                          # physics start curve, same jobs (Stage 1 baseline)
    print(f"[net] scoring {len(jobs)} (airfoil, layout, tap count) cases, {sum(len(c.rows_of[j[0]]) for j in jobs)} curves")
    lines = []

    def score(part):                                         # a piece of the jobs at a time: the memory stays small
        r_all = np.concatenate([c.rows_of[a] for a, _, _, _ in part])
        mk = np.concatenate([np.repeat(taps_mask(t)[None], len(c.rows_of[a]), 0) for a, _, _, t in part])
        raw, spread, fit, base = net_predict(torch, dev, nets, inputs, out_scale, noisy[r_all], mk, c.ev_af[r_all],
                                             c.alpha_given[r_all], return_base=True, hard=False, lre=c.lre[r_all])
        pred = hard_limits(raw) if HARD_LIMITS else raw
        cn, cm = force_integrals(pred, xg)
        d2 = (pred - ev[r_all]) ** 2
        bcn, bcm = force_integrals(base, xg)
        b2 = ((base - ev[r_all]) ** 2) @ w_chord
        at = 0
        for a, name, k, taps in part:
            r, sl = c.rows_of[a], slice(at, at + len(c.rows_of[a]))
            at += len(r)
            s_ = c.split_of[a]
            lines.append((c.names[a], s_, k, name, len(r), d2[sl].mean(), (d2[sl] @ w_chord).mean(),
                          ((cn[sl] - c.true_int[0][r]) ** 2).mean(), ((cm[sl] - c.true_int[1][r]) ** 2).mean(),
                          np.sqrt((spread[sl] ** 2).mean()), (fit[sl] - alpha_true[r]).mean(), ((fit[sl] - alpha_true[r]) ** 2).mean()))
            blines.append((c.names[a], s_, k, name, "physics_start", "", len(r), float(b2[sl].mean()),
                           float(((bcn[sl] - c.true_int[0][r]) ** 2).mean()), float(((bcm[sl] - c.true_int[1][r]) ** 2).mean())))
            if name != "predicted" or k not in NET_DIAG_KS:
                continue
            d = acc.setdefault((s_, k), {"d2": np.zeros(2 * NX), "rows": 0, "taps": np.zeros(2 * len(REGION_NAMES)),
                                         "airfoils": 0, "out": 0, "readings": 0})
            d["d2"] += d2[sl].sum(axis=0)
            d["rows"] += len(r)
            d["taps"] += np.bincount(cols_pt[taps], minlength=2 * len(REGION_NAMES))
            d["airfoils"] += 1
            dev_ = np.abs(noisy[r][:, taps] - base[sl][:, taps])
            d["out"] += int((dev_ > thr[np.searchsorted(CAND, taps)]).sum())
            d["readings"] += dev_.size
            if k == REF["taps"]:
                p_ = raw[sl]                                 # the rule checks look at the network BEFORE the hard limits
                diag16.append(pd.DataFrame({"split": s_, "band": band[r], "cpw": d2[sl] @ w_chord,
                                            "te": np.abs(p_[:, NX - 1] - p_[:, 2 * NX - 1]), "top": p_.max(axis=1),
                                            "fit_err": fit[sl] - alpha_true[r]}))
    part, size = [], 0
    for j in jobs:
        part.append(j)
        size += len(c.rows_of[j[0]])
        if size >= 100_000:
            score(part)
            part, size = [], 0
    if part:
        score(part)
    res = pd.DataFrame(lines, columns=["airfoil", "split", "taps", "layout", "n", "cp_mse", "cpw_mse", "cn_mse", "cm_mse",
                                       "spread", "fit_minus_true", "fit_minus_true_sq"])
    pd.set_option("display.width", 220)
    order_l = ["uniform", "global_best", "qr", "predicted"] + (["predicted_free"] if c.constrained else [])
    # ---- Stage 1: the same jobs rebuilt by the baseline methods
    t_b = time.time()
    blines += linear_baselines(c, jobs, w_chord, stats)
    mcols = ["airfoil", "split", "taps", "layout", "method", "setting", "n", "cpw_mse", "cn_mse", "cm_mse"]
    mt = pd.concat([res.assign(method="network", setting="")[mcols], pd.DataFrame(blines, columns=mcols)], ignore_index=True)
    print(f"\n=== METHODS on the same airfoils, rows, tap positions and noisy readings (noise {REF['noise']}, angle error "
          f"{PANEL_ALPHA_ERR:g} deg): chord-fair Cp RMSE / CN RMSE ({time.time() - t_b:.0f} s) ===\n"
          " network = this model; physics_start = its panel-method curve at the fitted angle, before the network; gappy_pod and\n"
          " ridge = linear rebuild from the training curves (setting chosen on validation airfoils only). qr = pivoted-QR taps.")
    for split in pd.unique(mt.split):
        d = mt[(mt.split == split) & mt.taps.isin(NET_EVAL_KS) & mt.layout.isin(["uniform", "qr", "predicted"])]
        full = d.groupby(["airfoil", "taps", "layout"]).method.nunique()
        keep = set(full[full == len(BASE_METHODS)].index)
        d = d[[(x, k, l_) in keep for x, k, l_ in zip(d.airfoil, d.taps, d.layout)]]
        if not len(d):
            continue
        tab = pd.concat({"Cp chord": rmse(d, "cpw_mse", ["method", "layout", "taps"]).unstack(["layout", "taps"]),
                         "CN": rmse(d, "cn_mse", ["method", "layout", "taps"]).unstack(["layout", "taps"])}, axis=1)
        print(f"--- {split} ({d.airfoil.nunique()} airfoils)")
        print(tab.reindex(list(BASE_METHODS)).round(4).to_string())
    pm = mt[mt.layout == "predicted"]
    print("\n=== METHODS with the PREDICTED layouts, every tap count: chord-fair Cp RMSE (test and validation splits) ===")
    print(rmse(pm, "cpw_mse", ["split", "method", "taps"]).unstack("taps").reindex(
        [(s_, m_) for s_ in pd.unique(pm.split) for m_ in BASE_METHODS]).dropna(how="all").round(4).to_string())
    pt = paired_table(mt, ["predicted", "qr"], NET_EVAL_KS, 1)
    print(f"\n=== PAIRED: network minus baseline, per TEST airfoil (equal weight), chord-fair Cp RMSE; mean and 95% bootstrap "
          f"interval ({BASE_BOOT} draws over airfoils); negative = network better ===")
    print(pt.round(4).to_string(index=False) if len(pt) else "(no test airfoils)")
    print(f"\n=== NETWORK rebuild on new airfoils, {NET_EVAL_KS} taps: chord-fair Cp RMSE / CN RMSE (same airfoils for every "
          "layout) ===")
    for split in pd.unique(res.split):
        d = res[(res.split == split) & res.taps.isin(NET_EVAL_KS)]
        ok_ = d.groupby(["airfoil", "taps"]).layout.nunique()
        full = set(ok_[ok_ == len(order_l)].index)
        d = d[[(x, k) in full for x, k in zip(d.airfoil, d.taps)]]
        tab = pd.concat({"Cp chord": rmse(d, "cpw_mse", ["layout", "taps"]).unstack("taps"),
                         "CN": rmse(d, "cn_mse", ["layout", "taps"]).unstack("taps")}, axis=1).reindex(order_l)
        print(f"--- {split} ({d.airfoil.nunique()} airfoils)")
        print(tab.round(4).to_string())
    p = res[res.layout == "predicted"]
    print("\n=== NETWORK rebuild with the PREDICTED layouts, every tap count: chord-fair Cp RMSE (plain Cp RMSE in brackets) ===")
    t1, t2 = rmse(p, "cpw_mse", ["split", "taps"]).unstack("taps"), rmse(p, "cp_mse", ["split", "taps"]).unstack("taps")
    print(t1.round(4).astype(str).add(" (").add(t2.round(3).astype(str)).add(")").to_string())
    print(f"angle fit: fitted minus true angle, mean {np.average(p.fit_minus_true, weights=p.n):+.2f} deg, RMS "
          f"{np.sqrt(np.average(p.fit_minus_true_sq, weights=p.n)):.2f} deg (the given angle had a random error of {PANEL_ALPHA_ERR:g} deg).\n"
          " The fitted angle is the IDEAL-FLOW angle that matches the taps; a real (viscous) airfoil makes less lift than ideal flow,\n"
          " so a fitted angle below the true one is expected (the mean). In the tunnel the same fit estimates the angle offset alpha0.")
    # ---- uncertainty: spread calibrated on validation airfoils (predicted layouts), coverage per test split
    pr = p.assign(e=np.sqrt(p.cpw_mse))
    vr = pr[pr.split.isin(VAL_SPLITS)]
    factor = max((float(np.quantile(d.e / np.maximum(d.spread, 1e-12), COVERAGE, method="higher")) for _, d in vr.groupby("split")),
                 default=np.nan)                             # holds for at least COVERAGE of EACH validation group
    cov_ = (pr.e <= factor * np.maximum(pr.spread, 1e-12)).groupby(pr.split).mean()
    print(f"\n=== uncertainty: per airfoil and tap count, chord-fair Cp error <= {factor:.2f} x spread of the {len(nets)} networks "
          f"(factor from validation, {COVERAGE:.0%}); share of cases where that holds ===\n" + cov_.round(3).to_string())
    # ---- count model from the NETWORK's errors (validation airfoils, predicted layouts)
    v_cpw, v_cn = net_pivot(vr, "cpw_mse"), net_pivot(vr, "cn_mse")
    feats = dict(zip(m["eval_names"], m["eval_features"]))
    xv = np.c_[np.array([feats[n] for n in v_cpw.index]), np.ones(len(v_cpw))]
    folds = np.random.default_rng([SEED, 65]).permutation(len(v_cpw)) % 5
    v_group = v_cpw.index.map(dict(zip(vr.airfoil, vr.split))).to_numpy()
    w_cpw, safe_cpw = fit_count_model(xv, v_cpw.to_numpy(), folds, v_group)
    w_cn, safe_cn = fit_count_model(xv, v_cn.reindex(index=v_cpw.index).to_numpy(), folds, v_group)
    net_count_report(res, feats, w_cpw, safe_cpw, w_cn, safe_cn)
    # ---- diagnosis tables
    splits_ = [s_ for s_ in DIAG_SPLITS if s_ in set(res.split)]
    k1, k2 = NET_DIAG_KS
    reg_cols = [f"{s_} {r_}" for s_ in ("up", "low") for r_ in REGION_NAMES]
    print(f"\n=== DIAGNOSIS 1: why can MORE taps give a LARGER error? Predicted layouts, {k1} against {k2} taps ===\n"
          f" (a) plain Cp RMSE in each chord region (up = upper surface, low = lower surface; % = x/c)")
    ta, tb, tc = [], [], []
    for s_ in splits_:
        for k in NET_DIAG_KS:
            d = acc.get((s_, k))
            if d is None:
                continue
            e_pt = d["d2"] / max(d["rows"], 1)
            ta.append([s_, k] + [float(np.sqrt(e_pt[cols_pt == j].mean())) for j in range(2 * len(REGION_NAMES))])
            tb.append([s_, k] + list(d["taps"] / max(d["airfoils"], 1)))
            tc.append((s_, k, d["out"] / max(d["readings"], 1)))
    print(pd.DataFrame(ta, columns=["split", "taps"] + reg_cols).set_index(["split", "taps"]).round(3).to_string())
    print(" (b) where the taps are: average number of taps per airfoil in each region")
    print(pd.DataFrame(tb, columns=["split", "taps"] + reg_cols).set_index(["split", "taps"]).round(1).to_string())
    print(" (c) share of tap readings further from the physics start curve than 99% of the validation readings at that position\n"
          "     (validation is about 1%; much more = the network gets inputs outside the range it learned from)")
    print(pd.DataFrame(tc, columns=["split", "taps", "share"]).set_index(["split", "taps"]).share.unstack("taps").round(3).to_string())
    print(" (d) spread of the 5 networks (they disagree more on inputs they have not learned) and the angle fit, per tap count")
    q_ = p[p.taps.isin(NET_DIAG_KS)]
    key = [q_.split, q_.taps]
    w_ = q_.n.groupby(key).sum()
    td = pd.DataFrame({"network spread": ((q_.spread ** 2 * q_.n).groupby(key).sum() / w_) ** 0.5,
                       "fitted - true angle, mean": (q_.fit_minus_true * q_.n).groupby(key).sum() / w_,
                       "fitted - true angle, RMS": ((q_.fit_minus_true_sq * q_.n).groupby(key).sum() / w_) ** 0.5})
    print(td.reindex([(s_, k) for s_ in splits_ for k in NET_DIAG_KS]).dropna(how="all").round(3).to_string())
    if diag16:
        dg = pd.concat(diag16, ignore_index=True)
        dg["split"] = pd.Categorical(dg.split, [s_ for s_ in splits_])
        dg["band"] = pd.Categorical(dg.band, list(ALPHA_BANDS))
        print(f"\n=== DIAGNOSIS 2: error by angle of attack ({REF['taps']} predicted taps): chord-fair Cp RMSE (number of curves) ===")
        e_b = dg.groupby(["split", "band"], observed=False).cpw.mean() ** 0.5
        n_b = dg.groupby(["split", "band"], observed=False).size()
        print(e_b.round(4).astype(str).str.cat(" (" + n_b.astype(str) + ")").unstack("band").to_string())
        print(f"\n=== DIAGNOSIS 3: angle fit by angle of attack ({REF['taps']} predicted taps): fitted minus true angle, "
              "mean / RMS (deg) ===")
        fm = dg.groupby(["split", "band"], observed=False).fit_err.mean()
        fr = dg.groupby(["split", "band"], observed=False).fit_err.apply(lambda v: float(np.sqrt((v ** 2).mean())) if len(v) else np.nan)
        print(fm.round(2).astype(str).str.cat(" / " + fr.round(2).astype(str)).unstack("band").to_string())
        te_tol, top_tol, stag_tol = rules
        print(f"\n=== DIAGNOSIS 4: physics rules ({REF['taps']} predicted taps): share of the network's RAW curves (before the hard "
              "limits) that break each rule; the same for the XFOIL curves in brackets ===\n" +
              (" (every delivered prediction obeys 'trailing edge' and 'Cp above 1' exactly: HARD_LIMITS is on)\n" if HARD_LIMITS else "") +
              f" trailing edge: upper and lower Cp differ there by more than 0.02 | Cp above 1: largest Cp above 1.01 | "
              f"stagnation: largest Cp below {stag_tol:.3f}\n (the training rules only punish breaks beyond what 1% of the "
              "XFOIL training curves show)")
        xf = pd.DataFrame({"split": meta.split, "te": np.abs(ev[:, NX - 1] - ev[:, 2 * NX - 1]), "top": ev.max(axis=1)})
        t4 = []
        for s_ in splits_:
            d, x_ = dg[dg.split == s_], xf[xf.split == s_]
            if not len(d):
                continue
            t4.append((s_, f"{(d.te > 0.02).mean():.1%} ({(x_.te > 0.02).mean():.1%})",
                       f"{(d.top > 1.01).mean():.1%} ({(x_.top > 1.01).mean():.1%})",
                       f"{(d.top < stag_tol).mean():.1%} ({(x_.top < stag_tol).mean():.1%})"))
        print(pd.DataFrame(t4, columns=["split", "trailing edge", "Cp above 1", "stagnation"]).to_string(index=False))
    # ---- plots of a few test airfoils with the network curves
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
    shown, curves, plots = [], [], []
    end = ("" if c.constrained else "_nolimits") + NET_FILES[c.version] + suffix
    for split in [s_ for s_ in pd.unique(res.split) if s_ not in VAL_SPLITS]:
        e16 = p[(p.split == split) & (p.taps == REF["taps"])].set_index("airfoil").cpw_mse.sort_values()
        shown += [(split, e16.index[int(q * (len(e16) - 1))]) for q in np.linspace(0.1, 0.9, PLACE_SHOW)] if len(e16) else []
    for split, n in dict.fromkeys(shown):
        a = c.where[n]
        taps = constrained_top(m["eval_scores"][c.eidx[n]], REF["taps"], c.geom(n))
        r = c.rows_of[a]
        pick = r[np.argsort(alpha_true[r])][np.linspace(0, len(r) - 1, 3).astype(int)]
        pc, sp_, ft = net_predict(torch, dev, nets, inputs, out_scale, noisy[pick], np.repeat(taps_mask(taps)[None], len(pick), 0),
                                  c.ev_af[pick], c.alpha_given[pick], lre=c.lre[pick])
        for jj, rr in enumerate(pick):
            for q_ in range(2 * NX):
                curves.append((n, split, float(meta.alpha.iloc[rr]), float(ft[jj]), float(meta.re.iloc[rr]),
                               "upper" if q_ < NX else "lower", float(xg[q_ % NX]), float(ev[rr, q_]), float(pc[jj, q_]),
                               float(factor * sp_[jj]), q_ in set(taps)))
        if plt is None:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        try:
            yu, yl, _ = md.gna.read_airfoil(shape_path(n, c.source.get(n, "gen")))
            ax[0].plot(md.gna.XG, yu, "k-", md.gna.XG, yl, "k-", lw=1)
            tx = xg[taps % NX]
            ax[0].plot(tx, np.where(taps < NX, np.interp(tx, md.gna.XG, yu), np.interp(tx, md.gna.XG, yl)), "ro",
                       label=f"predicted taps ({REF['taps']})")
            ax[0].set_aspect("equal")
            ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, frameon=False)
        except Exception:
            pass
        ax[0].set_title(f"{n} ({split})")
        for jj, (rr, col) in enumerate(zip(pick, ("tab:blue", "tab:orange", "tab:green"))):
            for half, ls in ((slice(0, NX), "-"), (slice(NX, 2 * NX), "--")):
                ax[1].plot(xg, ev[rr, half], color=col, ls=ls, lw=1.5)
                ax[1].plot(xg, pc[jj, half], color=col, ls=ls, lw=0.8, marker=".", ms=3)
            ax[1].plot(xg[taps % NX], noisy[rr, taps], "o", color=col, mfc="none")
            ax[1].plot([], [], color=col, label=f"alpha {meta.alpha.iloc[rr]:g} (fitted {ft[jj]:.1f}), Re {meta.re.iloc[rr]:g}")
        ax[1].invert_yaxis()
        ax[1].set_xlabel("x/c")
        ax[1].set_ylabel("Cp")
        ax[1].set_title("NETWORK: thick = XFOIL, thin with dots = predicted, circles = taps; solid upper, dashed lower", fontsize=8)
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        plots.append(f"net_{split}_{n}{end}.png")
        fig.savefig(PLACE_DIR / plots[-1], dpi=110)
        plt.close(fig)
    files = [f"placement_net_results_{c.ntag}{suffix}.csv", f"placement_net_curves_{c.ntag}{suffix}.csv", f"placement_net_{c.ntag}{suffix}.npz",
             f"placement_net_methods_{c.ntag}{suffix}.csv", f"placement_net_paired_{c.ntag}{suffix}.csv"]
    res.to_csv(PLACE_DIR / files[0], index=False)
    mt.to_csv(PLACE_DIR / files[3], index=False)
    pt.to_csv(PLACE_DIR / files[4], index=False)
    pd.DataFrame(curves, columns=["airfoil", "split", "alpha", "alpha_fitted", "re", "surface", "x_c", "cp_xfoil", "cp_network",
                                 "range_plus_minus", "is_tap"]).to_csv(PLACE_DIR / files[1], index=False)
    np.savez(PLACE_DIR / files[2], w_cpw=w_cpw, safe_cpw=safe_cpw, w_cn=w_cn, safe_cn=safe_cn, calib=factor,
             limits=np.array(c.limits), tap_counts=np.array(TAP_COUNTS))
    return {"factor": factor, "w_cpw": w_cpw, "w_cn": w_cn, "files": files, "plots": plots}


def net_material(c, mu, out_scale, alpha_ms, re_ms, fit_range, w_equal, t0):
    """What a network is trained on, from net_setup's c (shared by --placement-net and --placement-net-ncrit): the
    training airfoils' own Task A layouts (masks), the training rows as one tensor, the physics-rule tolerances, the
    input builder, the training weights and the validation rows (the PREDICTED Task A layouts of the validation airfoils,
    a random tap count per row, fixed). mu, out_scale, alpha_ms, re_ms, fit_range: the input scaling (from the training
    curves for a new run; from the saved networks when training continues). -> SimpleNamespace."""
    torch, dev, m, train, train_rows = c.torch, c.dev, c.m, c.train, c.train_rows
    # ---- the training airfoils' own Task A layouts, as masks
    tnames = list(m["train_names"])
    own = np.zeros((len(tnames), len(TAP_COUNTS), len(CAND)), dtype=bool)
    with one_thread():
        for i, n in enumerate(tnames):
            for j, k in enumerate(TAP_COUNTS):
                taps = constrained_top(m["train_scores"][i], k, c.geom(n))
                if taps is not None:
                    own[i, j] = taps_mask(taps)
        for n in m["eval_names"]:                           # shapes of the scored airfoils, once
            c.geom(n)
    tidx = {n: i for i, n in enumerate(tnames)}
    print(f"[net] {len(tnames)} training airfoils with their own layouts; {own.any(axis=2).mean():.0%} of (airfoil, tap count) "
          f"can be built; {time.time() - t0:.0f} s")
    # ---- training rows and rules from the XFOIL curves
    tr_af = train_rows.airfoil.map(c.where).to_numpy()
    tr_ti = train_rows.airfoil.map(lambda n: tidx.get(n, -1)).to_numpy()
    rules = net_rules(train)
    tr_lre = np.log10(train_rows.re.to_numpy(np.float64))
    print(f"[net] rules from the training curves: trailing-edge difference {rules[0]:.4f}, largest Cp {rules[1]:.4f}, "
          f"stagnation: the curve's largest Cp at least {rules[2]:.4f} ({NET_RULE_QUANTILE:.0%} of curves are below it)")
    t_rows = torch.from_numpy(np.concatenate([train, tr_af[:, None].astype(np.float32), train_rows.alpha.to_numpy(np.float32)[:, None],
                                              tr_ti[:, None].astype(np.float32)] +
                                             ([tr_lre[:, None].astype(np.float32)] if re_ms is not None else []), axis=1)).to(dev)
    inputs = net_parts(torch, dev, c.v0, c.v90, c.bad, mu, out_scale, alpha_ms, re_ms, fit_range)
    w_chord = chord_weights(c.xg)
    w_train = (1 - w_equal) * w_chord / w_chord.mean() + w_equal              # half chord-fair, half every point equal
    # validation: the PREDICTED Task A layouts of the validation airfoils, a random tap count per row (fixed)
    rng = np.random.default_rng([SEED, 64])
    val_rows = np.flatnonzero(c.meta.split.isin(VAL_SPLITS).to_numpy())
    vmask = np.zeros((len(val_rows), len(CAND)), dtype=bool)
    keep = np.ones(len(val_rows), dtype=bool)
    for j, r in enumerate(val_rows):
        n = c.names[c.ev_af[r]]
        taps = constrained_top(m["eval_scores"][c.eidx[n]], TAP_COUNTS[rng.integers(len(TAP_COUNTS))], c.geom(n)) if n in c.eidx else None
        if taps is None:
            keep[j] = False
        else:
            vmask[j] = taps_mask(taps)
    val_rows, vmask = val_rows[keep], vmask[keep]
    T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)
    val = (T(c.noisy[val_rows]), T(vmask, torch.bool), T(c.ev_af[val_rows], torch.long), T(c.alpha_given[val_rows]), T(c.ev[val_rows])) + \
        ((T(c.lre[val_rows]),) if re_ms is not None else ())
    if not len(val_rows):
        raise SystemExit("no validation rows (the validation airfoils 'val' and 'val_uiuc' are missing from the data files)")
    return SimpleNamespace(own=own, t_rows=t_rows, rules=rules, inputs=inputs, w_train=w_train, val=val, n_val=len(val_rows))


def run_placement_net(scheme, limits=(CHORD_MM, TAP_SPACING_MM, MIN_THICKNESS_MM), max_passes=NET_MAX_PASSES):
    t0 = time.time()
    c = net_setup(scheme, limits, f"one network for any tap layout, version {NET_VERSION}", NET_VERSION)
    torch, dev, train, train_rows = c.torch, c.dev, c.train, c.train_rows
    mu, cov, _, _ = train_statistics(train)
    out_scale = float(np.sqrt(np.trace(cov) / len(cov)))
    alpha_ms = (float(train_rows.alpha.mean()), float(train_rows.alpha.std()))
    tr_lre = np.log10(train_rows.re.to_numpy(np.float64))
    re_ms = (float(tr_lre.mean()), float(tr_lre.std())) if NET_USE_RE else None
    mat = net_material(c, mu, out_scale, alpha_ms, re_ms, NET_FIT_RANGE, NET_W_EQUAL, t0)
    own, t_rows, rules, inputs, w_train, val = mat.own, mat.t_rows, mat.rules, mat.inputs, mat.w_train, mat.val
    print(f"[net] PyTorch {torch.__version__}, device {dev}; {len(train)} training rows; {len(MLP_SEEDS)} networks, hidden layers {MLP_HIDDEN}, "
          f"at most {max_passes} passes; {NET_OWN_SHARE:.0%} of rows with their own Task A layout, the rest random; "
          f"angle fit +-{NET_FIT_RANGE:g} deg; stopping rule on {mat.n_val} validation rows with predicted layouts")
    print(f"[net] version {NET_VERSION} settings: training tap noise {NET_NOISE:g}, given-angle error {NET_ALPHA_ERR:g} deg, "
          f"training weights {NET_W_EQUAL:.0%} every point equal + {1 - NET_W_EQUAL:.0%} chord-fair, Re input "
          f"{'yes' if NET_USE_RE else 'no'}; scoring as before (tap noise {REF['noise']:g}, angle error {PANEL_ALPHA_ERR:g} deg, "
          f"chord-fair error)")
    # resume files: one per network, rewritten after every pass; the key ties them to these data and settings
    fp = lambda t_: float(t_.double().sum()) if hasattr(t_, "double") else float(np.asarray(t_, np.float64).sum())
    run_key = hashlib.sha1(repr((c.ntag, tuple(MLP_HIDDEN), MLP_BATCH, MLP_LR, max_passes, MLP_PATIENCE, NET_OWN_SHARE, NET_NOISE,
                                 NET_ALPHA_ERR, NET_W_EQUAL, NET_USE_RE, NET_FIT_RANGE, re_ms, tuple(rules), tuple(map(float, alpha_ms)), tuple(t_rows.shape), fp(t_rows[::997]),
                                 fp(own), fp(mu), fp(out_scale), tuple(val[0].shape), fp(val[0][::97]), fp(val[1][::97]))).encode()).hexdigest()
    resume = [PLACE_DIR / f"placement_net_{c.ntag}_training_{j}.pt" for j in range(1, len(MLP_SEEDS) + 1)]
    found = [j for j, f_ in enumerate(resume, 1) if f_.exists()]
    if found:
        print(f"[net] saved training state found for network(s) {', '.join(map(str, found))}: they continue where they stopped "
              f"(or are loaded if finished), as long as the data and settings are unchanged")
    nets = []
    for j, sd in enumerate(MLP_SEEDS, 1):
        net, rec = net_train(torch, dev, t_rows, inputs, own, mu, out_scale, w_train, rules, val, sd,
                             log=f"[net] network {j}/{len(MLP_SEEDS)}:", max_passes=max_passes,
                             ckpt=resume[j - 1], key=f"{run_key}-seed{sd}", use_re=NET_USE_RE)
        nets.append(net)
        print(f"\r[net] network {j}/{len(MLP_SEEDS)}: {rec['passes']} passes, best was pass {rec['best_pass']}, validation "
              f"Cp RMSE {rec['val_rmse']:.4f} (with the training weights, not the chord-fair error of v1), {rec['s_per_pass']:.1f} s per pass, {time.time() - t0:.0f} s so far" +
              (" (stopped by the pass limit, not by the stopping rule)" if rec["limit"] else "") + " " * 20)
    del t_rows, val, mat
    out = net_evaluate(c, nets, inputs, out_scale, rules)
    torch.save({"states": [{k: v.cpu() for k, v in n_.state_dict().items()} for n_ in nets], "hidden": list(MLP_HIDDEN),
                "mu": torch.as_tensor(mu), "out_scale": out_scale, "alpha_ms": list(alpha_ms), "calib": out["factor"],
                "torch": str(torch.__version__), "version": NET_VERSION, "re_ms": list(re_ms) if re_ms else None,
                "fit_range": NET_FIT_RANGE, "noise": NET_NOISE, "alpha_err": NET_ALPHA_ERR, "w_equal": NET_W_EQUAL},
               PLACE_DIR / f"placement_net_{c.ntag}.pt")
    for f_ in resume:                                        # the run is complete: the resume files are no longer needed
        f_.unlink(missing_ok=True)
    print(f"\nremoved the resume files placement_net_{c.ntag}_training_1..{len(MLP_SEEDS)}.pt (the finished networks are in "
          f"placement_net_{c.ntag}.pt)")
    print(f"\nsaved in {PLACE_DIR}: {', '.join(out['files'])} (count model), placement_net_{c.ntag}.pt (the networks), "
          f"{len(out['plots'])} plots of this run (per test split, airfoils from the 10th to the 90th percentile of the "
          f"{REF['taps']}-tap error):\n  " + ", ".join(out["plots"]) + f"\ntotal time {time.time() - t0:.0f} s")


def load_nets(torch, dev, path):
    """Saved networks of --placement-net, either version. -> (networks, settings: mu, out_scale, alpha_ms, calib, re_ms
    (None = no Re input), fit_range, version). v1 files (30 Nov 2026) have no Re input and a 6 deg angle fit."""
    saved = torch.load(path, map_location=dev)
    st = {"mu": saved["mu"].cpu().numpy(), "out_scale": float(saved["out_scale"]), "alpha_ms": tuple(saved["alpha_ms"]),
          "calib": float(saved["calib"]), "re_ms": tuple(saved["re_ms"]) if saved.get("re_ms") else None,
          "fit_range": float(saved.get("fit_range", NET_FIT_RANGE_V1)), "version": saved.get("version", "v1"),
          # 5 Dec 2026: the XFOIL Ncrit each network was trained on (files before then: all NCRIT_DATA), the data files of
          # the other Ncrit values, the version they were made from, and every saved setting (save_nets writes them back)
          "ncrit": [float(v) for v in saved.get("ncrit", [NCRIT_DATA] * len(saved["states"]))],
          "ncrit_files": {str(k): list(v) for k, v in dict(saved.get("ncrit_files", {})).items()},
          "base": saved.get("base"), "meta": {k: v for k, v in saved.items() if k != "states"}}
    nets = []
    for sd in saved["states"]:
        n_ = net_build(torch, tuple(saved["hidden"]), st["re_ms"] is not None).to(dev)
        n_.load_state_dict(sd)
        nets.append(n_.eval())
    return nets, st


def save_nets(torch, path, nets, meta, **changes):
    """Networks with their settings, in the file format of --placement-net (load_nets reads it). meta: the saved settings
    of the networks they were made from (load_nets(...)[1]['meta']); changes: the settings that differ."""
    def plain(v):                                            # numpy values -> Python ones: torch.load reads them safely
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        return v
    obj = {k: (v if hasattr(v, "detach") else plain(v)) for k, v in {**meta, **changes}.items()}
    save_atomic(torch, {**obj, "torch": str(torch.__version__),
                        "states": [{k: v.detach().cpu() for k, v in n_.state_dict().items()} for n_ in nets]}, path)


def run_placement_net_rescore(scheme, limits=(CHORD_MM, TAP_SPACING_MM, MIN_THICKNESS_MM), version=NET_VERSION):
    """--placement-net-rescore: the networks saved by --placement-net, scored again on the CURRENT data files without any
    training (for example after the UIUC XFOIL data was redone). Every file written ends in _rescore; the saved
    networks and the files of the training run are not changed. Networks made FROM saved ones (NET_DERIVED: v2ft, v2nc,
    v2ncft) have no training run and no count-model file: for them the error-band factor of this scoring is stored in
    their own .pt file (the only change), since no other step computes it. -> that factor."""
    t0 = time.time()
    c = net_setup(scheme, limits, f"the SAVED {version} networks scored again on the current data files (no training)", version)
    torch, dev = c.torch, c.dev
    ppath, npath = PLACE_DIR / f"placement_net_{c.ntag}.pt", PLACE_DIR / f"placement_net_{c.ntag}.npz"
    derived = version in NET_DERIVED
    how = {"v2nc": "py ml_cohort.py --placement-net-ncrit ...", "v2ft": "py aspire_test.py --finetune",
           "v2ncft": "py aspire_test.py --finetune --net v2nc"}.get(version, "py ml_cohort.py --placement-net")
    for f_ in (ppath,) + (() if derived else (npath,)):
        if not f_.exists():
            raise SystemExit(f"{f_} not found. Run  {how}  first (same limits).")
    for f_ in (c.mpath, ppath) + ((npath,) if npath.exists() else ()):
        print(f"  reads {f_} (saved {time.strftime('%Y-%m-%d %H:%M', time.localtime(f_.stat().st_mtime))})")
    nets, st = load_nets(torch, dev, ppath)
    mu, out_scale, alpha_ms = st["mu"], st["out_scale"], st["alpha_ms"]
    mu_now, _, _, _ = train_statistics(c.train)
    same = mu_now.shape == mu.shape and np.allclose(mu_now, mu, atol=1e-6)
    print(f"[rescore] {len(nets)} networks loaded; training curves the same as when the networks were trained: "
          f"{'yes' if same else 'NO - the training data changed since then; these scores do not describe that run'}")
    with one_thread():
        for n in c.m["eval_names"]:
            c.geom(n)
    inputs = net_parts(torch, dev, c.v0, c.v90, c.bad, mu, out_scale, alpha_ms, st["re_ms"], st["fit_range"])
    out = net_evaluate(c, nets, inputs, out_scale, net_rules(c.train), suffix="_rescore")
    if derived:
        print(f"\n[rescore] {version}: made from the saved {NET_DERIVED[version]} networks, not by a training run, so there is no "
              f"count-model file {npath.name} to compare with")
        save_nets(torch, ppath, nets, st["meta"], calib=float(out["factor"]),
                  calib_source=f"--placement-net-rescore {time.strftime('%Y-%m-%d %H:%M')}: the XFOIL validation airfoils")
        print(f"[rescore] error-band factor (XFOIL validation) stored in {ppath.name}: {out['factor']:.4f} (it held "
              f"{st['calib']:.4f}, copied from the networks it was made from); nothing else in the file changed")
        print(f"saved in {PLACE_DIR}: {', '.join(out['files'])}, {len(out['plots'])} plots (names end in _rescore); "
              f"total time {time.time() - t0:.0f} s")
        return float(out["factor"])
    old = np.load(npath)
    print(f"\n[rescore] checks against the training run (they agree only if the validation airfoils and the scoring rules are "
          f"unchanged; a new split or the hard limits (HARD_LIMITS {HARD_LIMITS}) change them a little): calibration factor "
          f"{out['factor']:.4f} now, {float(old['calib']):.4f} saved; count model "
          + ("not comparable: it was made with other tap counts " + str(tuple(int(v) for v in old["tap_counts"])) if "tap_counts" in old.files
             and not np.array_equal(old["tap_counts"], TAP_COUNTS) else
             'the same' if np.allclose(out['w_cpw'], old['w_cpw'], equal_nan=True) and np.allclose(out['w_cn'], old['w_cn'], equal_nan=True)
             else 'DIFFERENT'))
    print(f"saved in {PLACE_DIR}: {', '.join(out['files'])}, {len(out['plots'])} plots (names end in _rescore); "
          f"total time {time.time() - t0:.0f} s")
    return float(out["factor"])


def ncrit_files(files):
    """--placement-net-ncrit FILE ...: -> ([(source, path)], the one Ncrit they hold). The source comes from the file
    name (dataset_gen... or dataset_uiuc..., as run_full.py names them); every file must hold one and the same Ncrit."""
    paths, values = [], {}
    for f in files:
        p = Path(f)
        if not p.exists():
            raise SystemExit(f"{p} not found")
        src = "gen" if p.name.startswith("dataset_gen") else "uiuc" if p.name.startswith("dataset_uiuc") else None
        if src is None:
            raise SystemExit(f"{p.name}: the name must start with dataset_gen or dataset_uiuc (as run_full.py writes them)")
        if src in (s_ for s_, _ in paths):
            raise SystemExit(f"two files for the source '{src}'")
        with np.load(p) as z:
            if "ncrit" not in z.files:
                raise SystemExit(f"{p}: no 'ncrit' column")
            u = np.unique(z["ncrit"].astype(np.float64))
            n_rows = len(z["ncrit"])
        if len(u) != 1:
            raise SystemExit(f"{p}: more than one Ncrit in the file ({', '.join(f'{v:g}' for v in u)})")
        values[p] = float(u[0])
        paths.append((src, p))
        print(f"[ncrit] {p}: {src}, Ncrit {u[0]:g}, {n_rows} rows")
    if len(set(values.values())) != 1:
        raise SystemExit("the files hold different Ncrit values: " + ", ".join(f"{p.name} {v:g}" for p, v in values.items()))
    return paths, next(iter(values.values()))


def run_placement_net_ncrit(scheme, files, limits=(CHORD_MM, TAP_SPACING_MM, MIN_THICKNESS_MM), base=NET_VERSION,
                            max_passes=NCRIT_MAX_PASSES):
    """--placement-net-ncrit (Fix 4, 5 Dec 2026): an ensemble whose spread carries the transition uncertainty. The
    saved networks of version base are loaded; the first NCRIT_KEEP stay as they are (trained on XFOIL Ncrit 9), the
    others start from their saved weights and continue training (step size NCRIT_LR, at most max_passes passes, same
    stopping rule) on XFOIL files made with another Ncrit (normally a subset of the shapes). Input scaling, layouts,
    noise and rules are those of the base networks, so all five read the taps the same way and differ only in the
    physics they learned. Saved as placement_net_<split>_<base>nc.pt with the Ncrit of each network; then scored on the
    Ncrit 9 files exactly like --placement-net-rescore, which also stores the error-band factor in that file. The
    training state is saved after every pass: run the same command again after a stop."""
    t0 = time.time()
    out_version = base + "nc"
    if out_version not in NET_FILES:
        raise SystemExit(f"--ncrit-base {base}: no version {out_version} is defined (NET_FILES); start from v2")
    paths, ncrit = ncrit_files(files)
    tag = scheme + ("" if limits[1] > 0 or limits[2] > 0 else "_nolimits")
    bpath, opath = PLACE_DIR / f"placement_net_{tag}{NET_FILES[base]}.pt", PLACE_DIR / f"placement_net_{tag}{NET_FILES[out_version]}.pt"
    if not bpath.exists():
        raise SystemExit(f"{bpath} not found. Run  py ml_cohort.py --placement-net  first (same limits).")
    c = net_setup(scheme, limits, f"{base} networks continued on XFOIL Ncrit {ncrit:g} -> version {out_version}", base, paths=paths)
    torch, dev = c.torch, c.dev
    print(f"  reads {bpath} (saved {time.strftime('%Y-%m-%d %H:%M', time.localtime(bpath.stat().st_mtime))})")
    base_nets, st = load_nets(torch, dev, bpath)
    if st["re_ms"] is None:
        raise SystemExit(f"{bpath.name} holds networks without the Re input (v1): start from v2")
    if ncrit in st["ncrit"]:
        raise SystemExit(f"the {base} networks already include Ncrit {ncrit:g} ({st['ncrit']}): nothing new to learn")
    keep, cont = list(range(min(NCRIT_KEEP, len(base_nets)))), list(range(min(NCRIT_KEEP, len(base_nets)), len(base_nets)))
    if not cont:
        raise SystemExit(f"{bpath.name} holds only {len(base_nets)} networks: none left to continue on Ncrit {ncrit:g}")
    meta = st["meta"]
    mat = net_material(c, st["mu"], st["out_scale"], st["alpha_ms"], st["re_ms"], st["fit_range"],
                       float(meta.get("w_equal", NET_W_EQUAL)), t0)
    noise, alpha_err = float(meta.get("noise", NET_NOISE)), float(meta.get("alpha_err", NET_ALPHA_ERR))
    hidden = tuple(meta["hidden"])
    print(f"[ncrit] {len(base_nets)} {base} networks (Ncrit {', '.join(f'{v:g}' for v in st['ncrit'])}): networks "
          f"{', '.join(str(j + 1) for j in keep)} kept, {', '.join(str(j + 1) for j in cont)} continue on Ncrit {ncrit:g}: "
          f"{len(mat.t_rows)} training rows, {mat.n_val} validation rows, step size {NCRIT_LR:g}, at most {max_passes} passes, "
          f"settings of the {base} networks (tap noise {noise:g}, angle error {alpha_err:g} deg, angle fit "
          f"+-{st['fit_range']:g} deg, hidden layers {hidden}); PyTorch {torch.__version__}, device {dev}")
    fp = lambda t_: float(t_.double().sum()) if hasattr(t_, "double") else float(np.asarray(t_, np.float64).sum())
    run_key = hashlib.sha1(repr((out_version, c.tag, ncrit, NCRIT_LR, max_passes, MLP_PATIENCE, MLP_BATCH, keep, cont,
                                 tuple(mat.t_rows.shape), fp(mat.t_rows[::997]), fp(mat.own), tuple(mat.rules),
                                 tuple(mat.val[0].shape), fp(mat.val[0][::97]), fp(mat.val[4][::97]),
                                 [fp(next(iter(n_.parameters())).detach()) for n_ in base_nets])).encode()).hexdigest()
    resume = {j: PLACE_DIR / f"placement_net_{tag}{NET_FILES[out_version]}_training_{j + 1}.pt" for j in cont}
    new = []
    for j in cont:
        net, rec = net_train(torch, dev, mat.t_rows, mat.inputs, mat.own, st["mu"], st["out_scale"], mat.w_train, mat.rules,
                             mat.val, MLP_SEEDS[j % len(MLP_SEEDS)] + 100, log=f"[ncrit] network {j + 1}:", noise=noise,
                             hidden=hidden, lr=NCRIT_LR, max_passes=max_passes, alpha_err=alpha_err, ckpt=resume[j],
                             key=f"{run_key}-{j}", use_re=True, init=base_nets[j].state_dict())
        new.append(net)
        print(f"\r[ncrit] network {j + 1}: {rec['passes']} passes, best was pass {rec['best_pass']}, validation Cp RMSE "
              f"{rec['val_rmse']:.4f} on the Ncrit {ncrit:g} validation curves, {rec['s_per_pass']:.1f} s per pass, "
              f"{time.time() - t0:.0f} s so far" + (" (stopped by the pass limit)" if rec["limit"] else "") + " " * 20)
    nets = [base_nets[j] for j in keep] + new
    ncrits = [st["ncrit"][j] for j in keep] + [ncrit] * len(new)
    del mat, c
    save_nets(torch, opath, nets, meta, version=out_version, base=base, ncrit=ncrits,
              ncrit_files={**st["ncrit_files"], f"{ncrit:g}": [f"{s_}:{p_}" for s_, p_ in paths]},
              calib_source=f"copied from {bpath.name}; replaced by the scoring below", made=time.strftime("%Y-%m-%d %H:%M"))
    for f_ in resume.values():
        f_.unlink(missing_ok=True)
    print(f"\n[ncrit] saved {opath} ({len(nets)} networks, Ncrit {', '.join(f'{v:g}' for v in ncrits)}); the resume files "
          f"are removed. Now the scoring on the Ncrit {NCRIT_DATA:g} XFOIL files (as --placement-net-rescore):\n")
    factor = run_placement_net_rescore(scheme, limits, out_version)
    print(f"\n[ncrit] done: {opath.name}, error-band factor {factor:.4f} (the {base} networks: {st['calib']:.4f}); "
          f"total time {time.time() - t0:.0f} s. Next:  py aspire_test.py --net {out_version}  (the real-air band of this "
          "ensemble on ASPIRE)")




# =====================================================================================================
# 7. SELF-TEST - WHY: the maths is checked on made-up data whose right answer is known exactly.
# =====================================================================================================
def selftest():
    rng = np.random.default_rng(1)
    xg = 0.5 * (1 - np.cos(np.linspace(0, np.pi, NX)))
    phase = rng.uniform(0, np.pi, (5, 2))                    # 5 smooth made-up modes, different on the two surfaces
    basis = np.array([np.r_[np.sin((j + 0.5) * np.pi * xg + phase[j, 0]), np.sin((j + 0.3) * np.pi * xg + phase[j, 1])]
                      for j in range(5)]).T
    make = lambda n: (0.3 + rng.standard_normal((n, 5)) @ (basis * [1.0, 0.7, 0.5, 0.3, 0.2]).T).astype(np.float32)
    train, test = make(4000), make(500)
    mu, cov, modes, energy = train_statistics(train)
    checks = [("POD finds that the made-up data has exactly 5 modes", bool(energy[4] > 1e-6 and energy[5] < 1e-9))]
    for layout, _, taps in [l for l in tap_layouts(modes) if l[0] != "random" and len(l[2]) == 8]:
        checks.append((f"{layout} layout: 8 different candidate taps", len(set(taps)) == 8 and set(taps) <= set(CAND)))
        p = linear_predict(mu, gappy_pod_matrix(modes, taps, 5), taps, test[:, taps])
        checks.append((f"gappy POD, {layout} taps, no noise: exact reconstruction", bool(np.abs(p - test).max() < 1e-3)))
        p = linear_predict(mu, ridge_matrix(cov, taps, 1e-8), taps, test[:, taps])
        checks.append((f"ridge, {layout} taps, no noise: exact reconstruction", bool(np.abs(p - test).max() < 1e-3)))
    taps = CAND[::12]
    idx, dist = knn_neighbours(np.ascontiguousarray(train[:, taps]), train[:50, taps], 3)
    checks.append(("knn: the nearest neighbour of a training row is that row", bool((idx[:, 0] == np.arange(50)).all())))
    checks.append(("knn with 1 neighbour returns that training curve", bool(np.abs(knn_predict(train, idx, dist, 1) - train[:50]).max() < 1e-6)))
    brute = np.argsort(((train[:, taps][None, :, :] - test[:20, taps][:, None, :]) ** 2).sum(axis=2), axis=1)[:, :3]
    idx, _ = knn_neighbours(np.ascontiguousarray(train[:, taps]), test[:20, taps], 3)
    checks.append(("knn neighbours equal a brute-force search", bool((idx == brute).all())))
    flat = np.r_[np.zeros(NX), np.ones(NX)][None, :].astype(np.float32)          # upper Cp 0, lower Cp 1
    cn, cm = force_integrals(flat, xg)
    checks.append(("uniform loading: CN = 1 and CM about the quarter chord = -0.25",
                   bool(abs(cn[0] - 1) < 1e-3 and abs(cm[0] + 0.25) < 1e-3)))
    noisy = test[:, taps] + 0.2 * rng.standard_normal((len(test), len(taps))).astype(np.float32)
    e = [((linear_predict(mu, ridge_matrix(cov, taps, d), taps, noisy) - test) ** 2).mean() for d in (1e-8, 1e-1)]
    checks.append(("with noisy taps, damped ridge beats undamped ridge", bool(e[1] < e[0])))
    meta = pd.DataFrame({"split": "test", "family": "a", "re": 1e5, "band": ["x"] * 250 + ["y"] * 250})
    t = score_table(meta, (np.r_[np.ones(250), 3 * np.ones(250)],) * 3, {})
    checks.append(("scores: row-weighted RMSE over groups is right", bool(abs(rmse(t, "cp_mse", ["split"]).iloc[0] - np.sqrt(2)) < 1e-12)))
    # --- Stage 1 baselines: run on network-style jobs, settings chosen on validation airfoils only
    c_ = SimpleNamespace(xg=xg, ev=test, noisy=test.copy(), names=["v1", "v2", "t1"], split_of={0: "val", 1: "val", 2: "test"},
                         rows_of={0: np.arange(0, 150), 1: np.arange(150, 300), 2: np.arange(300, 500)})
    c_.true_int = force_integrals(test, xg)
    taps8 = uniform_taps(8)
    bl = pd.DataFrame(linear_baselines(c_, [(a, "uniform", 8, taps8) for a in range(3)], chord_weights(xg), (mu, cov, modes)),
                      columns=["airfoil", "split", "taps", "layout", "method", "setting", "n", "cpw_mse", "cn_mse", "cm_mse"])
    checks.append(("baselines: no noise and 5 modes -> gappy POD picks r >= 5 on validation and rebuilds the test airfoil exactly",
                   bool((bl[bl.method == "gappy_pod"].setting >= 5).all() and bl[(bl.method == "gappy_pod") & (bl.split == "test")].cpw_mse.max() < 1e-8)))
    c_.noisy = test.copy(); c_.noisy[:300] += 0.2 * rng.standard_normal((300, test.shape[1])).astype(np.float32)
    bl2 = pd.DataFrame(linear_baselines(c_, [(a, "uniform", 8, taps8) for a in range(3)], chord_weights(xg), (mu, cov, modes)),
                       columns=bl.columns)
    checks.append(("baselines: the setting is chosen from validation airfoils only (noisy validation -> damped ridge, also on test)",
                   bool((bl2[bl2.method == "ridge"].setting > 1e-8).all())))
    mt_ = pd.DataFrame({"airfoil": [f"a{i}" for i in range(40)] * 2, "split": "test", "taps": 8, "layout": "predicted",
                        "method": ["network"] * 40 + ["ridge"] * 40, "n": 10,
                        "cpw_mse": np.r_[np.full(40, 0.01), np.full(40, 0.04)] ** 1})
    pt_ = paired_table(mt_, ["predicted"], (8,), 0)
    want = np.sqrt(0.01) - np.sqrt(0.04)
    checks.append(("paired table: network minus baseline per airfoil, exact when every airfoil differs equally; significant",
                   bool(len(pt_) == 1 and abs(pt_.network_minus_baseline.iloc[0] - want) < 1e-12 and pt_.significant.iloc[0] == "yes")))
    mt_.loc[mt_.method == "ridge", "cpw_mse"] = np.where(np.arange(40) % 2, 0.0001, 0.04)   # half better, half worse
    pt_ = paired_table(mt_, ["predicted"], (8,), 0)
    checks.append(("paired table: the 95% interval contains the true mean difference of a mixed case",
                   bool(pt_.ci95_low.iloc[0] <= pt_.network_minus_baseline.iloc[0] <= pt_.ci95_high.iloc[0])))
    # --- checks added with the later models
    wn, wm = force_weights(xg)
    cn, cm = force_integrals(test, xg)
    checks.append(("force weights give the same CN and CM as the integration",
                   bool(np.abs(test @ wn - cn).max() < 1e-5 and np.abs(test @ wm - cm).max() < 1e-5)))
    taps = uniform_taps(8)
    a, b = scales(mu, cov, taps)
    zt, zs = (train[:1500, taps] - mu[taps]) / a, (test[:, taps] - mu[taps]) / a
    f = gp_fit(zt, train[:1500].astype(np.float64) - mu, 2.0 * np.sqrt(8), 1e-6)
    p, var = gp_predict(zt, f, 2.0 * np.sqrt(8), zs, with_var=True)
    e = float(np.sqrt(((p + mu - test) ** 2).mean()))
    p0, var0 = gp_predict(zt, f, 2.0 * np.sqrt(8), zt[:50], with_var=True)
    far = gp_predict(zt, f, 2.0 * np.sqrt(8), zs[:5] + 100.0, with_var=True)
    checks.append((f"gp learns the known map from 8 taps (Cp RMSE {e:.4f})", e < 0.03))
    checks.append(("gp: returns its training curves, with almost no uncertainty there",
                   bool(np.abs(p0 + mu - train[:50]).max() < 1e-2 and var0.max() < 1e-3)))
    checks.append(("gp: far from all training cases it returns the mean curve with full uncertainty",
                   bool(np.abs(far[0]).max() < 1e-6 and np.abs(far[1] - 1).max() < 1e-6)))
    s = np.abs(rng.standard_normal(4000)) + 0.1
    err = (np.abs(rng.standard_normal(4000)) * s * 3.0) ** 2
    m2 = pd.DataFrame({"split": ["val"] * 2000 + ["test"] * 2000, "family": "a", "re": 1e5, "band": "x"})
    g = uncertainty_columns(score_table(m2, (err,) * 3, {}), m2, (err,), s, (m2.split == "val").to_numpy())
    cov_val, cov_test = g.set_index("split").coverage[["val", "test"]]
    checks.append((f"calibration: covers {COVERAGE:.0%} of validation exactly and about that of like test data ({cov_test:.3f})",
                   bool(abs(cov_val - COVERAGE) < 1e-3 and abs(cov_test - COVERAGE) < 0.03)))
    # --- checks of the panel method (physics stage)
    def karman_trefftz(eps, camber, tau_deg, alpha, t):
        """Exact Karman-Trefftz airfoil (trailing-edge angle tau) and its exact surface speed (free stream 1)."""
        n_kt, mu_c = 2 - np.radians(tau_deg) / np.pi, complex(-eps, camber)
        r = abs(1 - mu_c)
        zeta = mu_c + r * np.exp(1j * (np.angle(1 - mu_c) - t))
        p, q = (zeta + 1) ** n_kt, (zeta - 1) ** n_kt
        gam = 4 * np.pi * r * np.sin(alpha + np.arcsin(camber / r))
        w = np.exp(-1j * alpha) - r ** 2 * np.exp(1j * alpha) / (zeta - mu_c) ** 2 + 1j * gam / (2 * np.pi * (zeta - mu_c))
        with np.errstate(all="ignore"):
            speed = np.abs(w * (p - q) ** 2 / (4 * n_kt ** 2 * (zeta - 1) ** (n_kt - 1) * (zeta + 1) ** (n_kt - 1)))
        return n_kt * (p + q) / (p - q), speed, gam

    al = np.radians(4.0)
    errs = []
    for m in (PANELS, 2 * PANELS):
        t = np.linspace(0, 2 * np.pi, m + 1)                # clockwise from the trailing edge
        z, _, gam = karman_trefftz(0.1, 0.06, 12.0, al, t)
        v0, v90 = vortex_panel(z.real, z.imag)
        cp_p = 1 - (np.cos(al) * v0 + np.sin(al) * v90) ** 2
        _, sp, _ = karman_trefftz(0.1, 0.06, 12.0, al, 0.5 * (t[:-1] + t[1:]))
        ch = z.real.max() - z.real.min()
        xr = (0.5 * (z.real[:-1] + z.real[1:]) - z.real.min()) / ch
        inner = (xr > 0.01) & (xr < 0.99)
        errs.append(np.abs(cp_p - (1 - sp ** 2))[inner].max())
        lift = -(np.sum(cp_p * np.diff(z.real)) * np.cos(al) + np.sum(cp_p * np.diff(z.imag)) * np.sin(al)) / ch
        if m == PANELS:
            cl_err = abs(lift / (2 * gam / ch) - 1)
    checks.append((f"panel method against the exact Karman-Trefftz airfoil (camber, 12 deg tail, 4 deg): largest Cp error "
                   f"{errs[0]:.3f} with {PANELS} panels, {errs[1]:.3f} with {2 * PANELS}; lift error {100 * cl_err:.2f}%",
                   bool(errs[0] < 0.06 and errs[1] < 0.6 * errs[0] and cl_err < 0.01)))
    tt_ = np.linspace(0, 2 * np.pi, 801)
    z, _, _ = karman_trefftz(0.1, 0.06, 12.0, al, tt_)
    ch, x0 = z.real.max() - z.real.min(), z.real.min()
    zf, spf, _ = karman_trefftz(0.1, 0.06, 12.0, al, np.linspace(0, 2 * np.pi, 40_001))
    xf, cpf = (zf.real - x0) / ch, 1 - spf ** 2
    le = int(np.argmin(xf))
    exact = np.r_[np.interp(xg, xf[le:], cpf[le:]), np.interp(xg, xf[:le + 1][::-1], cpf[:le + 1][::-1])]
    xs, ys = ((z.real - x0) / ch)[::-1], (z.imag / ch)[::-1]     # counter-clockwise, as read_contour returns
    got = panel_cp(*[v[None] for v in panel_speeds(xs, ys, xg)], [4.0])[0]
    inner = np.tile((xg > 0.01) & (xg < 0.99), 2)
    checks.append((f"panel pipeline (spline, panels, stored grid): mean Cp error {np.abs(got - exact)[inner].mean():.4f} "
                   "against the exact solution, upper surface first",
                   bool(np.abs(got - exact)[inner].mean() < 0.02 and got[10] < got[NX + 10])))
    xx = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 121)))
    yt = 0.6 * (0.2969 * np.sqrt(xx) - 0.126 * xx - 0.3516 * xx ** 2 + 0.2843 * xx ** 3 - 0.1036 * xx ** 4)   # NACA 0012
    xs, ys = np.r_[xx[::-1], xx[1:]], np.r_[yt[::-1], -yt[1:]]
    sym = panel_speeds(xs, ys, xg)
    c0, c5 = panel_cp(*[v[None].repeat(2, 0) for v in sym], [0.0, 5.0])
    cn5 = trapz(c5[NX:] - c5[:NX], xg)
    checks.append((f"NACA 0012: equal upper and lower Cp at 0 deg; normal force {cn5:.4f} at 5 deg against the thin-airfoil "
                   f"estimate {2 * np.pi * (1 + 0.77 * 0.12) * np.sin(np.radians(5)):.4f} (within 3%)",
                   bool(np.abs(c0[:NX] - c0[NX:]).max() < 1e-6 and abs(cn5 / (2 * np.pi * 1.0924 * np.sin(np.radians(5))) - 1) < 0.03)))
    with tempfile.TemporaryDirectory() as d:
        selig, led = Path(d) / "s.dat", Path(d) / "l.dat"
        selig.write_text("n0012\n" + "\n".join(f"{a:.6f} {b:.6f}" for a, b in zip(xs, ys)) + "\n")
        led.write_text("n0012\n121. 121.\n\n" + "\n".join(f"{a:.6f} {b:.6f}" for a, b in zip(xx, yt)) + "\n\n" +
                       "\n".join(f"{a:.6f} {b:.6f}" for a, b in zip(xx, -yt)) + "\n")
        a1, a2 = read_contour(selig), read_contour(led)
        checks.append(("shape files: Selig and Lednicer layouts give the same contour, upper surface first",
                       bool(np.allclose(a1[0], a2[0]) and np.allclose(a1[1], a2[1]) and a1[1][len(a1[1]) // 4] > 0)))
    # --- checks of the tap placement (Task A)
    rp = np.random.default_rng(5)                                    # own random numbers: the later checks stay as before
    r5 = rp.standard_normal((300, 5)) @ basis.T                      # rank-5 made-up residuals
    rank = qr_ranking(r5)
    t5 = np.sort(rank[:5])
    _, _, vt5 = np.linalg.svd(r5 - r5.mean(0), full_matrices=False)
    md5 = vt5[:5].T
    rec = r5.mean(0) + (r5[:, t5] - r5.mean(0)[t5]) @ np.linalg.pinv(md5[t5]).T @ md5.T
    checks.append(("placement: the first 5 QR-ranked taps of rank-5 curves rebuild them exactly", bool(np.abs(rec - r5).max() < 1e-8)))
    cov5 = np.cov(r5.T, bias=True)
    g, sd = pr_gain(cov5, t5, 1e-12, noise=0.0)
    p5 = pr_predict(np.zeros_like(r5), r5.mean(0), g, t5, r5[:, t5])
    checks.append(("placement: panel_ridge with 5 taps rebuilds rank-5 residuals exactly and predicts ~0 error there",
                   bool(np.abs(p5 - r5).max() < 1e-5 and sd.max() < 1e-4)))
    wn_, wm_ = force_weights(xg)
    qq = cov5 + 0.01 * np.eye(2 * NX)
    first = greedy_ranking(qq, cov5 + 0.001 * np.eye(2 * NX), lambda k: 1e-3, wn_, wm_)[0][0]
    def direct(c):                                                   # expected objective of the 1-tap layout {c}
        cv = cov5 + 0.001 * np.eye(2 * NX)
        k_ = cv[:, [c]] / (cv[c, c] + 1e-3 * cv[c, c] + TRAIN_NOISE ** 2)
        e_ = qq - k_ @ qq[[c], :] - qq[:, [c]] @ k_.T + k_ @ (qq[[c]][:, [c]] + TRAIN_NOISE ** 2) @ k_.T
        return np.trace(e_) / 100 + PLACE_W_CN * wn_ @ e_ @ wn_ + PLACE_W_CM * wm_ @ e_ @ wm_
    checks.append(("placement: the first tap chosen one at a time is the best single tap by direct calculation",
                   bool(first == CAND[int(np.argmin([direct(c) for c in CAND]))])))
    lo = rp.standard_normal((4, 2 * NX, 20))
    lo = np.einsum("nij,nkj->nik", lo, lo)                           # 4 matrices of rank 20
    qw_, qv_, qr_ = q_compress(lo)
    wts = np.array([0.1, 0.2, 0.3, 0.4])
    checks.append(("placement: stored airfoil statistics are exact when their rank is at most 40",
                   bool(np.abs(q_mix(wts, qw_, qv_, qr_) - np.tensordot(wts, lo, 1)).max() < 1e-3 * np.abs(lo).max())))
    K_ = len(TAP_COUNTS)
    dec_ = np.linspace(0.3, 0.04, K_)                                # errors falling with the tap count
    i01 = next(i for i in range(K_) if dec_[i] <= 0.1)
    checks.append((f"placement: fewest taps for a target is found correctly (target 0.1 first met at {TAP_COUNTS[i01]} taps; "
                   "never met -> 0; met at once -> the smallest count)",
                   bool(list(min_taps(np.array([dec_, [0.3] * K_]), 0.1)) == [TAP_COUNTS[i01], 0]
                        and min_taps(np.array([0.05] * K_), 0.1) == TAP_COUNTS[0])))
    row_ = np.r_[0.3, 0.2, 0.04, 0.04, np.full(K_ - 4, 0.03)]      # 0.05 first met at count 3, 0.03 at count 5
    e10 = np.tile(row_, (10, 1))
    e10[9] = np.nan                                                  # 1 of 10 airfoils cannot take the taps
    fc_ = fixed_counts(e10, np.full_like(e10, 0.01))
    e10[8] = np.nan                                                  # now only 8 of 10 can: no count reaches 90%
    fc8 = fixed_counts(e10, np.full_like(e10, 0.01))
    checks.append(("placement: one fixed count = the fewest taps with which 90% of airfoils reach the target (9 of 10: yes; "
                   "8 of 10: none)", fc_["Cp chord <= 0.05"] == TAP_COUNTS[2] and fc_["Cp chord <= 0.03"] == TAP_COUNTS[4]
                   and set(fc8.values()) == {0}))
    ft = rp.standard_normal((20, 6))
    st = rp.uniform(size=(20, len(CAND)))
    checks.append(("placement: the nearest-shape method with 1 neighbour returns a training airfoil's own ranking",
                   bool(np.allclose(fit_layout_model("nearest", 1, ft, st)(ft[[7]])[0], st[7]))))
    xs_ = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 121)))
    with tempfile.TemporaryDirectory() as d_:
        f_ = Path(d_) / "n0012.dat"
        yt_ = 0.6 * (0.2969 * np.sqrt(xs_) - 0.126 * xs_ - 0.3516 * xs_ ** 2 + 0.2843 * xs_ ** 3 - 0.1036 * xs_ ** 4)
        f_.write_text("n0012\n" + "\n".join(f"{a_:.6f} {b_:.6f}" for a_, b_ in zip(np.r_[xs_[::-1], xs_[1:]], np.r_[yt_[::-1], -yt_[1:]])) + "\n")
        geom = tap_geometry(f_, 150.0, 4.0, 3.0, xg)
    ok_, s_, d_ = geom
    t_at = np.interp(xg[CAND % NX], xs_, 2 * yt_) * 150
    sc_ = rp.uniform(size=len(CAND))
    lay = [constrained_top(sc_, 12, geom), uniform_layout(12, geom),
           CAND[np.sort(np.searchsorted(CAND, greedy_ranking(cov5 + 0.01 * np.eye(2 * NX), cov5 + 0.001 * np.eye(2 * NX),
                                                             lambda k: 1e-3, wn_, wm_, geom)[0][:12]))]]
    def obeys(t):
        i_ = np.searchsorted(CAND, t)
        return bool(ok_[i_].all() and np.diff(np.sort(s_[i_])).min() >= 4.0 - 1e-9)
    checks.append(("limits: thickness is checked correctly on NACA 0012 (3 mm on a 150 mm chord)",
                   bool(np.array_equal(ok_, t_at >= 3.0 - 1e-6))))
    checks.append(("limits: score-ordered, evenly spaced and one-at-a-time layouts all keep 4 mm spacing and the thickness limit",
                   all(l_ is not None and len(l_) == 12 and obeys(l_) for l_ in lay)))
    small = (np.array([True, True, False, True, True, True]), np.array([0.0, 1.0, 2.0, 2.5, 4.0, 5.1]), 2.0)
    import itertools
    brute_ = max(len(c_) for r_ in range(7) for c_ in itertools.combinations(np.flatnonzero(small[0]), r_)
                 if all(abs(small[1][i] - small[1][j]) >= 2.0 for i, j in itertools.combinations(c_, 2)))
    checks.append((f"limits: most taps that fit equals a brute-force count ({brute_})", max_taps(small) == brute_))
    try:
        sk = gbt_fit(train[:, taps], (train.astype(np.float64) - mu) @ modes[:, :5])
        e = float(np.sqrt(((gbt_predict(sk, mu, modes, test[:, taps]) - test) ** 2).mean()))
        checks.append((f"gbt learns the known map from 8 taps better than the mean curve (Cp RMSE {e:.3f} against {test.std():.2f})", e < 0.3 * test.std()))
        skipped = []
    except SystemExit as ex:
        skipped = [f"  SKIP  the gbt check: {str(ex).splitlines()[0]}"]
    try:                                                     # the network checks need PyTorch; say so if they are skipped
        import torch
    except Exception as ex:
        torch = None
        skipped.append(f"  SKIP  the 18 network checks: PyTorch could not be loaded ({type(ex).__name__})")
    if torch is not None:
        dev = torch.device("cpu")
        tt = torch.from_numpy(train)
        val = make(500)
        kw = dict(noise=0.0, hidden=(64, 64), batch=256, max_passes=60, patience=60)
        n1, r1 = mlp_train(torch, dev, tt, taps, mu, a, b, val[:, taps], val, 0, **kw)
        n2, _ = mlp_train(torch, dev, tt, taps, mu, a, b, val[:, taps], val, 0, **kw)
        n3, _ = mlp_train(torch, dev, tt, taps, mu, a, b, val[:, taps], val, 1, **kw)
        p1, _ = mlp_predict(torch, dev, [n1], mu, a, b, taps, test[:, taps])
        p2, _ = mlp_predict(torch, dev, [n2], mu, a, b, taps, test[:, taps])
        p3, _ = mlp_predict(torch, dev, [n3], mu, a, b, taps, test[:, taps])
        pe, sp = mlp_predict(torch, dev, [n1, n3], mu, a, b, taps, test[:, taps])
        e = float(np.sqrt(((p1 - test) ** 2).mean()))
        checks.append((f"mlp learns the known map from 8 taps (Cp RMSE {e:.4f}, spread of the data {test.std():.2f})", e < 0.03))
        checks.append(("mlp: the same seed gives exactly the same network", bool(np.array_equal(p1, p2))))
        checks.append(("mlp: the ensemble prediction is the average of its networks, and its spread is right",
                       bool(np.abs(pe - (p1 + p3) / 2).max() < 1e-5 and
                            np.abs(sp - np.sqrt((((p1 - p3) / 2) ** 2).mean(axis=1))).max() < 1e-5 and not np.array_equal(p1, p3))))
        checks.append(("mlp: the pass with the lowest validation error is the one kept",
                       bool(abs(r1["val_rmse"] ** 2 - min(r1["history"])) < 1e-12 and
                            abs(float(((mlp_predict(torch, dev, [n1], mu, a, b, taps, val[:, taps])[0] - val) ** 2).mean()) - min(r1["history"])) < 1e-6)))
        # saved state after every pass: an interrupted training continues to exactly the same network
        g_ = torch.Generator().manual_seed(5)
        xs_ = torch.randn(400, 8, generator=g_)
        ys_ = torch.sin(xs_ @ torch.randn(8, 3, generator=g_))
        data_ = torch.cat([xs_, ys_], 1)
        calls_ = {"n": 0}

        def train_tiny(ckpt_, key_, fail_after=None):
            torch.manual_seed(3)
            net_ = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.SiLU(), torch.nn.Linear(16, 3))
            seen_ = {"v": 0}

            def bl_(rows):
                calls_["n"] += 1                                  # the input noise also checks that the random numbers resume
                return ((net_(rows[:, :8] + 0.01 * torch.randn(len(rows), 8)) - rows[:, 8:]) ** 2).mean()

            def ve_():
                seen_["v"] += 1
                if fail_after is not None and seen_["v"] > fail_after:
                    raise KeyboardInterrupt                      # stands for a crash in the middle of a pass
                return ((net_(xs_) - ys_) ** 2).mean()
            rec_ = fit_network(torch, net_, data_, bl_, ve_, "", 64, 1e-2, 8, 99, ckpt=ckpt_, key=key_)
            return [p_.detach().clone() for p_ in net_.parameters()], rec_
        same_ = lambda u_, v_: all(torch.equal(x_, y_) for x_, y_ in zip(u_, v_))
        w_ref, r_ref = train_tiny(None, None)
        with tempfile.TemporaryDirectory() as tmp_:
            ck_ = Path(tmp_) / "state.pt"
            try:
                train_tiny(ck_, "k", fail_after=3)
            except KeyboardInterrupt:
                pass
            saved_ = len(torch.load(ck_, weights_only=True)["history"])
            w_res, r_res = train_tiny(ck_, "k")
            checks.append((f"resume: after a crash in pass 4 the saved state holds {saved_} passes, and continuing gives exactly "
                           f"the network of an uninterrupted run", saved_ == 3 and same_(w_res, w_ref) and r_res["history"] == r_ref["history"]))
            n_before = calls_["n"]
            w_done, _ = train_tiny(ck_, "k")
            checks.append(("resume: a finished network is loaded, not trained again", calls_["n"] == n_before and same_(w_done, w_ref)))
            w_new, _ = train_tiny(ck_, "other data")
            checks.append(("resume: a saved state from other data or settings is ignored (trained from the start)",
                           calls_["n"] > n_before and same_(w_new, w_ref)))
            (Path(tmp_) / "bad.pt").write_bytes(b"not a checkpoint")
            w_bad, _ = train_tiny(Path(tmp_) / "bad.pt", "k")
            checks.append(("resume: a damaged state file is ignored (trained from the start)", same_(w_bad, w_ref)))
        n4, _ = mlp_train(torch, dev, tt, taps, mu, a, b, val[:, taps], val, 0, phys=(wn, wm), **kw)
        p4, _ = mlp_predict(torch, dev, [n4], mu, a, b, taps, test[:, taps])
        e = float(np.sqrt(((p4 - test) ** 2).mean()))
        checks.append((f"phys learns the known map from 8 taps and is a different network from mlp (Cp RMSE {e:.4f})",
                       e < 0.05 and not np.array_equal(p1, p4)))
        feats = point_features(xg)
        vs = [(uniform_taps(k), val[:, uniform_taps(k)]) for k in (8, 16)]
        skw = dict(noise=0.0, batch=64, max_passes=30, patience=30, counts=(6, 16))
        s1, _ = set_train(torch, dev, tt, mu, b, feats, vs, val, 0, **skw)
        s2, _ = set_train(torch, dev, tt, mu, b, feats, vs, val, 0, **skw)
        other = np.sort(rng.choice(CAND, 12, replace=False))          # a layout it was never stopped on
        q1, _ = set_predict(torch, dev, [s1], mu, b, feats, other, test[:, other])
        q2, _ = set_predict(torch, dev, [s2], mu, b, feats, other, test[:, other])
        q3, _ = set_predict(torch, dev, [s1], mu, b, feats, other[::-1].copy(), test[:, other[::-1]])
        e = float(np.sqrt(((q1 - test) ** 2).mean()))
        checks.append((f"set: one network reconstructs from a random 12-tap layout it never saw as a whole "
                       f"(Cp RMSE {e:.3f} against {test.std():.2f} for the mean curve)", e < 0.25 * test.std()))
        checks.append(("set: the same seed gives exactly the same network", bool(np.array_equal(q1, q2))))
        checks.append(("set: the order in which the taps are given does not matter", bool(np.abs(q1 - q3).max() < 1e-4)))
        # panel_ml on made-up "viscous" data: truth = inviscid curve of a lower effective angle, with the pressure
        # recovery near the trailing edge reduced (as a boundary layer does). 30 NACA 4-digit shapes, 6 kept out.
        shapes = []
        for k in range(30):
            mc_, pc_, tc_ = rng.uniform(0, 0.05), rng.uniform(0.3, 0.5), rng.uniform(0.08, 0.16)
            yt_ = 5 * tc_ * (0.2969 * np.sqrt(xx) - 0.126 * xx - 0.3516 * xx ** 2 + 0.2843 * xx ** 3 - 0.1036 * xx ** 4)
            yc_ = np.where(xx < pc_, mc_ / pc_ ** 2 * (2 * pc_ * xx - xx ** 2), mc_ / (1 - pc_) ** 2 * (1 - 2 * pc_ + 2 * pc_ * xx - xx ** 2))
            shapes.append(panel_speeds(np.r_[xx[::-1], xx[1:]], np.r_[(yc_ + yt_)[::-1], (yc_ - yt_)[1:]], xg))
        sv0, sv90 = np.array([a for a, _ in shapes]), np.array([b for _, b in shapes])
        def made_up(af, alpha):
            inv = panel_cp(sv0[af], sv90[af], 0.85 * alpha - 0.5)
            w = np.tile(xg ** 3, 2)
            return (inv * (1 - w) + (0.05 + 0.002 * alpha[:, None]) * w).astype(np.float32), panel_cp(sv0[af], sv90[af], alpha)
        af_tr, a_tr = rng.integers(0, 24, 6000), rng.uniform(-4, 12, 6000)
        af_va, a_va = rng.integers(24, 30, 800), rng.uniform(-4, 12, 800)
        cp_tr, _ = made_up(af_tr, a_tr)
        cp_va, inv_va = made_up(af_va, a_va)
        mu_p = cp_tr.mean(axis=0, dtype=np.float64)
        osc = float(np.sqrt(((cp_tr - mu_p) ** 2).mean()))
        ptaps = uniform_taps(8)
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32))
        rows_t = T(np.c_[cp_tr, af_tr, a_tr])
        val_t = (T(cp_va[:, ptaps]), T(inv_va), T(a_va), T(np.zeros(800)), T(cp_va))
        pn, prec, pin = panel_ml_train(torch, dev, rows_t, T(sv0), T(sv90), T(np.zeros(30)), ptaps, mu_p, osc,
                                       (float(a_tr.mean()), float(a_tr.std())), (0.05, 1.05), val_t, 0,
                                       noise=0.0, hidden=(64, 64), batch=128, max_passes=30, patience=30, alpha_err=0.0)
        pp, _ = panel_ml_predict(torch, dev, [pn], pin, osc, cp_va[:, ptaps], inv_va, a_va, np.zeros(800))
        e_pm, e_inv = float(np.sqrt(((pp - cp_va) ** 2).mean())), float(np.sqrt(((inv_va - cp_va) ** 2).mean()))
        checks.append((f"panel_ml learns the made-up viscous change on 6 shapes it never saw (Cp RMSE {e_pm:.4f}; "
                       f"inviscid alone {e_inv:.4f})", e_pm < 0.25 * e_inv))
        # the any-layout network (--placement-net) on the same made-up data
        ams = (float(a_tr.mean()), float(a_tr.std()))
        inp = net_parts(torch, dev, sv0, sv90, np.zeros(30, dtype=bool), mu_p, osc, ams)
        a_true = np.round(rp.uniform(-4, 10, 50) * 4) / 4                # angles on the 0.25 deg search grid
        ideal = panel_cp(sv0[af_va[:50]], sv90[af_va[:50]], a_true).astype(np.float32)
        mk_ = np.zeros((50, len(CAND)), dtype=bool)
        mk_[:, np.searchsorted(CAND, uniform_taps(8))] = True
        x_, base_, fit_ = inp(T(ideal), torch.as_tensor(mk_), torch.as_tensor(af_va[:50]), T(a_true + 2.0))
        checks.append(("net: the angle fit finds the angle of an ideal-flow curve exactly from 8 taps (given angle 2 deg off), "
                       "and the starting curve is then that curve", bool(np.abs(fit_.numpy() - a_true).max() < 1e-4 and
                                                                        np.abs(base_.numpy() - ideal).max() < 1e-4)))
        other_ = ideal.copy()
        other_[:, np.setdiff1d(np.arange(2 * NX), CAND[mk_[0]])] += 0.5      # change the curve away from the taps
        x2_, _, _ = inp(T(other_), torch.as_tensor(mk_), torch.as_tensor(af_va[:50]), T(a_true + 2.0))
        checks.append(("net: values away from the taps do not reach the network", bool(torch.equal(x_, x2_))))
        own_ = np.zeros((24, len(TAP_COUNTS), len(CAND)), dtype=bool)
        for i_ in range(24):                                             # made-up 'own' layouts: random, every count
            for j_, k_ in enumerate(TAP_COUNTS):
                own_[i_, j_, rp.choice(len(CAND), k_, replace=False)] = True
        rows_n = T(np.c_[cp_tr, af_tr, a_tr, af_tr])
        vm_ = np.zeros((800, len(CAND)), dtype=bool)
        for i_ in range(800):
            vm_[i_, rp.choice(len(CAND), TAP_COUNTS[i_ % len(TAP_COUNTS)], replace=False)] = True
        val_n = (T(cp_va), torch.as_tensor(vm_), torch.as_tensor(af_va), T(a_va), T(cp_va))
        nn_, _ = net_train(torch, dev, rows_n, inp, own_, mu_p, osc, chord_weights(xg), (0.05, 1.05, 0.5), val_n, 0,
                           noise=0.0, hidden=(64, 64), batch=128, max_passes=30, patience=30, alpha_err=0.0)
        tm_ = np.zeros((800, len(CAND)), dtype=bool)                     # new random layouts, 8 taps each
        for i_ in range(800):
            tm_[i_, rp.choice(len(CAND), 8, replace=False)] = True
        pn_, sp_, ft_ = net_predict(torch, dev, [nn_], inp, osc, cp_va, tm_, af_va, a_va)
        _, b_only, _ = inp(T(cp_va), torch.as_tensor(tm_), torch.as_tensor(af_va), T(a_va))
        e_net, e_fit = float(np.sqrt(((pn_ - cp_va) ** 2).mean())), float(np.sqrt(((b_only.numpy() - cp_va) ** 2).mean()))
        checks.append((f"net: one network rebuilds the made-up viscous curves of 6 unseen shapes from new random 8-tap layouts "
                       f"(Cp RMSE {e_net:.4f}; angle fit alone {e_fit:.4f}; inviscid at the given angle {e_inv:.4f})",
                       e_net < 0.5 * e_fit and e_fit < e_inv))
        # version 2: the Re input, and loading v1 (no Re, 6 deg fit) and v2 files
        inp_re = net_parts(torch, dev, sv0, sv90, np.zeros(30, dtype=bool), mu_p, osc, ams, (5.3, 0.2), NET_FIT_RANGE)
        lre1, lre2 = torch.full((50,), 5.3), torch.full((50,), 5.5)
        xr1, _, _ = inp_re(T(ideal), torch.as_tensor(mk_), torch.as_tensor(af_va[:50]), T(a_true + 2.0), lre1)
        xr2, _, _ = inp_re(T(ideal), torch.as_tensor(mk_), torch.as_tensor(af_va[:50]), T(a_true + 2.0), lre2)
        try:
            inp_re(T(ideal), torch.as_tensor(mk_), torch.as_tensor(af_va[:50]), T(a_true + 2.0))
            raised = False
        except ValueError:
            raised = True
        nre = net_build(torch, (16,), use_re=True)
        checks.append(("net, version 2: the Re input adds one column (the rest unchanged), a network built for it takes it, "
                       "and a missing Re is an error", bool(xr1.shape[1] == x_.shape[1] + 1 and torch.equal(xr1[:, :-1], x_)
                                                           and torch.allclose(xr2[:, -1] - xr1[:, -1], torch.full((50,), 1.0))
                                                           and nre(xr1).shape == (50, 2 * NX) and raised)))
        with tempfile.TemporaryDirectory() as td:
            n1, n2 = net_build(torch, (16,)), net_build(torch, (16,), use_re=True)
            base_d = {"hidden": [16], "mu": torch.as_tensor(mu_p), "out_scale": osc, "alpha_ms": list(ams), "calib": 2.0}
            torch.save({**base_d, "states": [n1.state_dict()]}, Path(td) / "v1.pt")
            torch.save({**base_d, "states": [n2.state_dict()], "version": "v2", "re_ms": [5.3, 0.2], "fit_range": 8.0},
                       Path(td) / "v2.pt")
            l1, s1 = load_nets(torch, dev, Path(td) / "v1.pt")
            l2, s2 = load_nets(torch, dev, Path(td) / "v2.pt")
            with torch.no_grad():
                same = torch.equal(l1[0](x_), n1(x_)) and torch.equal(l2[0](xr1), n2(xr1))
        checks.append(("net files: a v1 file (no Re input) loads with the 6 deg angle fit and no Re, a v2 file with its own "
                       "settings, and both give exactly the saved networks' output",
                       bool(same and s1["re_ms"] is None and s1["fit_range"] == NET_FIT_RANGE_V1 and s1["version"] == "v1"
                            and s2["re_ms"] == (5.3, 0.2) and s2["fit_range"] == 8.0)))
    # --- added 01 Dec 2026 (version 2): data audit, Re input, loading v1 and v2 network files
    with tempfile.TemporaryDirectory() as td:
        th_ = np.linspace(0, np.pi, 60)
        xc_ = 0.5 * (1 - np.cos(th_))
        yt_ = 0.6 * (0.2969 * np.sqrt(xc_) - 0.126 * xc_ - 0.3516 * xc_ ** 2 + 0.2843 * xc_ ** 3 - 0.1015 * xc_ ** 4)
        for nm, sc_, sh_ in (("whole", 1.0, 0.0), ("piece", 0.8, 0.0), ("moved", 1.0, 0.1)):
            np.savetxt(Path(td) / f"{nm}.dat", np.c_[np.r_[xc_[::-1], xc_[1:]] * sc_ + sh_, np.r_[yt_[::-1], -yt_[1:]]],
                       header=nm, comments="")
        aud = shape_audit(["whole", "piece", "moved", "missing"], {}, "gen", lambda n, s_: Path(td) / f"{n}.dat")
    checks.append(("data audit: a whole airfoil passes; a piece (x 0 to 0.8), a moved shape (x 0.1 to 1.1) and a missing file "
                   "are caught with their reasons", set(aud) == {"piece", "moved", "missing"} and "0.800" in aud["piece"]
                   and "unreadable" in aud["missing"]))
    a5 = np.array([5.0, 5.0, 5.0])
    cpa = np.tile(np.r_[np.full(NX, -0.5), np.full(NX, 0.3)], (3, 1)).astype(np.float32)   # CN = 0.8 exactly
    cpa[2, 3] = 1.5
    cla = np.array([0.8 / np.cos(np.radians(5.0)), 0.3, 0.8 / np.cos(np.radians(5.0))])
    dfa, wya = row_audit(cpa, cla, np.zeros(3), a5, xg)
    checks.append(("data audit: a curve that matches XFOIL's CL/CD passes (CN difference "
                   f"{dfa[0]:.1e}); a curve with the wrong CL and a curve with Cp = 1.5 are flagged",
                   bool(dfa[0] < 1e-6 and list(wya) == ["", "CN mismatch", "Cp out of range"])))
    print("=== SELF-TEST ===")
    for line in skipped:
        print(line)
    for text, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    if not all(ok for _, ok in checks):
        raise SystemExit("A self-test FAILED.")


def main():
    ap = argparse.ArgumentParser(description="Train and score the model cohort on the fixed splits.")
    ap.add_argument("--scheme", choices=["logical", "random"], default="logical", help="which split column of ml_splits.csv")
    ap.add_argument("--leave-family", metavar="FAMILY", help="train without this family and test on it (logical split)")
    ap.add_argument("--re-holdout", action="store_true", help=f"train without Re {md.RE_HOLDOUT:g}")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help=f"comma-separated list from: {', '.join(ALL_MODELS)}; or 'all'; '+name' adds to the default three")
    ap.add_argument("--quick", action="store_true", help=f"only {REF['taps']} taps, uniform and qr layouts")
    ap.add_argument("--passes", type=int, default=None,
                    help=f"upper limit of training passes (default {MLP_MAX_PASSES} for the cohort, {NET_MAX_PASSES} for "
                         f"--placement-net, {NCRIT_MAX_PASSES} for --placement-net-ncrit)")
    ap.add_argument("--net-version", choices=sorted(NET_FILES), default=NET_VERSION,
                    help="which saved networks --placement-net-report and --placement-net-rescore read (v1 = 30 Nov 2026; "
                         "v2ft, v2nc, v2ncft = made from saved networks, 5 Dec 2026)")
    ap.add_argument("--no-knn", action="store_true", help="leave out the nearest-neighbour model")
    ap.add_argument("--mlp", action="store_true", help="old name for: --models +mlp")
    ap.add_argument("--mlp-quick", action="store_true", help="old name for: --models +mlp --quick")
    ap.add_argument("--placement", action="store_true", help="Task A: learn and test tap placement for new airfoils")
    ap.add_argument("--placement-for", metavar="FILE", help="Task A on a new shape file (after --placement)")
    ap.add_argument("--placement-net", action="store_true", help="train the any-layout network and score Task A with it (after --placement)")
    ap.add_argument("--placement-net-rescore", action="store_true",
                    help="score the saved --placement-net networks again on the current data files (no training)")
    ap.add_argument("--placement-net-report", action="store_true", help="tap-count tables per test split from the saved --placement-net files")
    ap.add_argument("--placement-net-ncrit", nargs="+", metavar="FILE",
                    help="continue the 4th and 5th saved networks on XFOIL files of another Ncrit (dataset_gen_... and/or "
                         "dataset_uiuc_... of run_full.py --ncrit N); saves version <base>nc")
    ap.add_argument("--ncrit-base", choices=[v for v in NET_FILES if v + "nc" in NET_FILES], default=NET_VERSION,
                    help="--placement-net-ncrit: the saved networks it starts from")
    ap.add_argument("--chord-mm", type=float, default=CHORD_MM, help="Task A: chord of the model in mm")
    ap.add_argument("--tap-spacing-mm", type=float, default=TAP_SPACING_MM, help="Task A: least distance between taps (0 = none)")
    ap.add_argument("--min-thickness-mm", type=float, default=MIN_THICKNESS_MM, help="Task A: least thickness at a tap (0 = none)")
    ap.add_argument("--data-check", action="store_true", help="the same as  py ml_data.py --check  (reads only)")
    ap.add_argument("--selftest", action="store_true", help="check the maths on made-up data and stop")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.data_check:
        return md.run_check(a.scheme)
    limits = (a.chord_mm, a.tap_spacing_mm, a.min_thickness_mm)
    if min(limits) < 0 or a.chord_mm <= 0:
        ap.error("--chord-mm must be above 0; the spacing and thickness limits 0 or above")
    if a.placement:
        with one_thread():
            return run_placement(a.scheme, limits)
    if a.placement_for:
        with one_thread():
            return apply_placement(a.placement_for, a.scheme, limits)
    if a.placement_net_report:
        return run_placement_net_report(a.scheme, limits, a.net_version)
    if a.placement_net_rescore:
        return run_placement_net_rescore(a.scheme, limits, a.net_version)
    if a.placement_net_ncrit:
        passes = NCRIT_MAX_PASSES if a.passes is None else a.passes
        if passes < 1:
            ap.error("--passes must be at least 1")
        return run_placement_net_ncrit(a.scheme, a.placement_net_ncrit, limits, a.ncrit_base, passes)
    if a.placement_net:
        passes = NET_MAX_PASSES if a.passes is None else a.passes
        if passes < 1:
            ap.error("--passes must be at least 1")
        return run_placement_net(a.scheme, limits, passes)
    if a.passes is None:
        a.passes = MLP_MAX_PASSES
    if a.leave_family and a.scheme != "logical":
        ap.error("--leave-family is used with the logical split")
    if a.passes < 1:
        ap.error("--passes must be at least 1")
    names = [n.strip() for n in a.models.split(",") if n.strip()]
    models = set(ALL_MODELS) if "all" in names else set()
    if any(n.startswith("+") for n in names):
        models |= set(DEFAULT_MODELS)
    models |= {n.lstrip("+") for n in names if n != "all"}
    if a.mlp or a.mlp_quick:
        models.add("mlp")
    if a.no_knn:
        models.discard("knn")
    unknown = models - set(ALL_MODELS)
    if unknown or not models:
        ap.error(f"unknown or missing model name(s) {sorted(unknown)}; choose from {', '.join(ALL_MODELS)}")
    run(a.scheme, a.leave_family, a.re_holdout, tuple(models), a.quick or a.mlp_quick, a.passes)


if __name__ == "__main__":
    main()