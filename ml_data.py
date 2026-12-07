"""ml_data.py - Stage 1 of the ML part: check the XFOIL data and fix the train / validation / test splits.

Run:   py ml_data.py                (audit + splits)
       py ml_data.py --skip-audit   (splits only; needs no XFOIL result files)
       py ml_data.py --check        (what the XFOIL files hold and what training uses; reads only, writes nothing)

The splits depend ONLY on the airfoil shapes (the .dat files) and on SEED, never on XFOIL results, so they
can be reproduced by anyone who has the shape files. All angles and Re of one airfoil always stay together.

TWO SPLIT SCHEMES are written, one column each, for the 5,600 generated shapes:
  split_random   the simple baseline: per family, a random 80 / 10 / 10 split. Nothing else is done, so
                 near-identical shapes can sit on both sides (the number of such "twins" is reported).
  split_logical  the headline split, built so that nothing leaks:
                   excluded_leak  shapes closer than NEAR_DUP_RMS to a held-out UIUC airfoil (they would leak
                                  the real-airfoil test set into training)
                   test_thick     the thickest EXTRAP_FRAC of the shapes   (extrapolation in thickness)
                   test_camber    the most cambered EXTRAP_FRAC of the rest (extrapolation in camber)
                   excluded_buffer  the few test_thick / test_camber shapes that still have a twin in train
                                  (shapes right at the border); removed so the extrapolation tests are clean
                   train/val/test the rest. Shapes closer than NEAR_DUP_RMS to each other are first joined
                                  into GROUPS (chains of twins), and whole groups are assigned, so a val or
                                  test shape never has a twin in train. Target 80 / 10 / 10 per family; a
                                  family that is one big chain of twins (ellipses) cannot be split this way
                                  and stays in train: it is tested by leave-one-family-out instead.
UIUC airfoils (same label in both columns): test_uiuc = the 20% hash hold-out of gen_new_airfoils.py;
  the other usable files are split like the generated shapes:
    excluded_leak  a twin (closer than NEAR_DUP_RMS) of a generated val / test / test_thick / test_camber shape or of
                   a test_uiuc airfoil: training on it would leak a test airfoil into training
    val_uiuc       about VAL_UIUC_FRAC of the rest, as whole twin groups chosen by a hash of the name; a group with a
                   twin among the generated training shapes stays in uiuc_train (validation must be new shapes)
    uiuc_train     the rest: TRAINING data (real airfoils), together with the generated 'train' shapes
  excluded = unusable files. The UIUC labels are made after, and never change, the labels of the generated shapes.
  UIUC training airfoils may be thicker or more cambered than where test_thick / test_camber start (user's choice,
  29 Nov: keep them); test_thick and test_camber are then extrapolation beyond the GENERATED shapes; the overlap
  is printed.
Two more tests need no label; they are rules for the later stages:
  Re hold-out             train without Re = RE_HOLDOUT, test on it.
  leave-one-family-out    train without one family (column family), test on that family.

Writes: data\\ml_splits.csv (one row per airfoil), data\\ml_splits_meta.json (settings and counts, for the
report), data\\ml_case_flags.csv (one row per airfoil and Re, from the XFOIL run log, if the log exists).
Reuses read_airfoil, thickness_camber and the UIUC hold-out table from gen_new_airfoils.py (keep that file).
Nothing is deleted or changed; every problem found is printed.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import gen_new_airfoils as gna

# =====================================================================================================
# 0. SETTINGS - every number that defines the split is here, and is copied into ml_splits_meta.json
# =====================================================================================================
SEED = 0                                   # fixes the random draws: same files + same SEED = same split
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.80, 0.10, 0.10
EXTRAP_FRAC = 0.05                         # share of the shapes in test_thick, and again in test_camber
VAL_UIUC_FRAC = 0.10                       # share of the UIUC training files kept for validation (val_uiuc)
NEAR_DUP_RMS = gna.DUP_RMS                 # 0.001 chord: the "same shape" cut-off already used in gen_new_airfoils.py
RE_HOLDOUT = 300000.0                      # Re hold-out rule for the later stages
CP_MAX_OK = 1.05                           # Cp above this is not physical (stagnation Cp = 1); reported only
ALPHA_MIN, ALPHA_MAX = -5.0, 30.0          # the XFOIL sweep
GEN_DIR = Path("data/airfoils_gen")
OUT_DIR = Path("data/xfoil_out")
GEN_NPZ, UIUC_NPZ = OUT_DIR / "dataset_gen.npz", OUT_DIR / "dataset_uiuc.npz"
GEN_LOG = OUT_DIR / "run_log_gen.csv"
SPLITS_CSV, META_JSON, FLAGS_CSV = Path("data/ml_splits.csv"), Path("data/ml_splits_meta.json"), Path("data/ml_case_flags.csv")
SCALARS = ("airfoil", "re", "ncrit", "alpha", "cl", "cd", "cm")
# what each label is used for in the later stages (ml_cohort.py reads these)
TRAIN_LABELS = {"gen": ("train",), "uiuc": ("uiuc_train",)}
VAL_LABELS = ("val", "val_uiuc")
TEST_LABELS = {"gen": ("test", "test_thick", "test_camber"), "uiuc": ("test_uiuc",)}


def family_of(name):
    """Family from the file name: gen_naca_0001 -> naca, plate_0007 -> plate, g2aero_0003 -> g2aero."""
    return "naca" if name.startswith("gen_naca_") else name.split("_")[0]


# =====================================================================================================
# 1. AUDIT - WHY: a model trained on broken rows learns nonsense, so the data is checked before anything
#    is built on it. It only reports; removing rows is a decision for the later stages.
# =====================================================================================================
def audit(label, path, family_fn):
    """Print the checks for one result file; return its rows (without Cp) as a DataFrame."""
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the XFOIL run first, or use --skip-audit.")
    z = np.load(path)
    df = pd.DataFrame({k: z[k] for k in SCALARS})
    cp = z["cp"]
    df["family"] = df["airfoil"].map(family_fn)
    print(f"\n=== AUDIT {label}: {path} ===")
    print(f"rows {len(df)}, airfoils {df.airfoil.nunique()}, Cp matrix {cp.shape}, xg points {len(z['xg'])}")
    print("rows per Re:", {f"{r:g}": int(n) for r, n in df.re.value_counts().sort_index().items()})
    print(f"alpha {df.alpha.min():g} to {df.alpha.max():g} (sweep {ALPHA_MIN:g} to {ALPHA_MAX:g}); "
          f"rows outside the sweep: {int(((df.alpha < ALPHA_MIN - 1e-9) | (df.alpha > ALPHA_MAX + 1e-9)).sum())}; "
          f"ncrit values {[float(v) for v in sorted(df.ncrit.unique())]}")
    bad_scalar = ~np.isfinite(df[["re", "alpha", "cl", "cd", "cm"]].to_numpy()).all(axis=1)
    bad_cp = ~np.isfinite(cp).all(axis=1)
    ok_cp = cp if not bad_cp.any() else cp[~bad_cp]          # no copy of the big matrix when all rows are fine
    print(f"rows with NaN/inf in CL/CD/CM: {int(bad_scalar.sum())}; in Cp: {int(bad_cp.sum())}")
    print(f"Cp range {ok_cp.min():.3f} to {ok_cp.max():.3f}; rows with Cp above {CP_MAX_OK}: "
          f"{int((ok_cp.max(axis=1) > CP_MAX_OK).sum())}; CD <= 0: {int((df.cd <= 0).sum())}; CD > 0.5: {int((df.cd > 0.5).sum())}")
    print(f"duplicate (airfoil, Re, alpha) rows: {int(df.duplicated(['airfoil', 're', 'alpha']).sum())}")
    if df.family.nunique() > 1:
        table = pd.crosstab(df.family, df.re.map(lambda r: f"{r:g}"))
        table["rows"] = table.sum(axis=1)
        table["airfoils"] = df.groupby("family").airfoil.nunique()
        print("rows per family and Re:\n" + table.to_string())
    return df


# =====================================================================================================
# 2. SHAPES - WHY: the splits are defined on geometry, so every airfoil is read onto one common x grid
#    (gna.XG, 200 points per surface); thickness and camber are measured from those points.
# =====================================================================================================
def read_shapes(paths):
    """-> (names, X) with X[i] = upper then lower surface heights of airfoil i; unreadable files are printed."""
    names, rows, bad = [], [], []
    for p in paths:
        try:
            yu, yl, _ = gna.read_airfoil(p)
            if not (np.isfinite(yu).all() and np.isfinite(yl).all()):
                raise ValueError("non-finite coordinates")
        except Exception as e:
            bad.append((p.name, str(e)[:60]))
            continue
        names.append(p.stem)
        rows.append(np.concatenate([yu, yl]))
    if bad:
        print(f"unreadable airfoil files ({len(bad)}), left out: {bad[:10]}{' ...' if len(bad) > 10 else ''}")
    return names, np.array(rows).reshape(-1, 2 * gna.NPTS)


def shape_table(names, X, family_fn):
    tc = np.array([gna.thickness_camber(x[:gna.NPTS], x[gna.NPTS:]) for x in X]).reshape(-1, 2)
    return pd.DataFrame({"airfoil": names, "family": [family_fn(n) for n in names],
                         "thickness": tc[:, 0], "camber": tc[:, 1]})


# =====================================================================================================
# 3. DISTANCES - WHY: "leak" needs a number. The distance between two airfoils is the RMS difference of
#    their surface heights (in chord lengths); below NEAR_DUP_RMS two shapes are treated as twins.
# =====================================================================================================
def squared_distances(A, B):
    """Sum of squared height differences between every row of A and every row of B."""
    return (A ** 2).sum(axis=1)[:, None] + (B ** 2).sum(axis=1)[None, :] - 2.0 * A @ B.T


def nearest_rms(A, B, chunk=1000):
    """For each shape in A: RMS distance to the nearest shape in B (inf if B is empty)."""
    out = np.full(len(A), np.inf)
    if len(B):
        for s in range(0, len(A), chunk):
            d2 = squared_distances(A[s:s + chunk], B).min(axis=1)
            out[s:s + chunk] = np.sqrt(np.maximum(d2, 0.0) / A.shape[1])
    return out


def twin_groups(X, tol, chunk=1000):
    """Group number for each shape: two shapes share a group if a chain of twins (distance < tol) links them.
    Shapes in different groups are therefore always at least tol apart."""
    n = len(X)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    limit = tol * tol * X.shape[1]
    for s in range(0, n, chunk):
        ii, jj = np.nonzero(squared_distances(X[s:s + chunk], X) < limit)
        for i, j in zip(ii + s, jj):
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


# =====================================================================================================
# 4. SPLITS
# =====================================================================================================
def random_split(table):
    """WHY: the plain baseline every paper reports. Per family, shuffle and cut 80 / 10 / 10."""
    split = np.empty(len(table), dtype=object)
    for fi, fam in enumerate(sorted(table.family.unique())):
        idx = np.random.default_rng([SEED, 1, fi]).permutation(np.flatnonzero(table.family.to_numpy() == fam))
        n_tr, n_va = int(round(TRAIN_FRAC * len(idx))), int(round(VAL_FRAC * len(idx)))
        split[idx[:n_tr]], split[idx[n_tr:n_tr + n_va]], split[idx[n_tr + n_va:]] = "train", "val", "test"
    return split


def logical_split(table, X, leak):
    """WHY: a test only means something if the model has not seen (almost) the same shape in training.
    Order matters: leaks out first, then the extrapolation sets, then the group-wise 80 / 10 / 10 split."""
    n = len(table)
    split = np.full(n, "", dtype=object)
    split[leak] = "excluded_leak"
    k = int(round(EXTRAP_FRAC * n))
    free = [i for i in np.argsort(-table.thickness.to_numpy(), kind="stable") if split[i] == ""]
    split[free[:k]] = "test_thick"
    free = [i for i in np.argsort(-np.abs(table.camber.to_numpy()), kind="stable") if split[i] == ""]
    split[free[:k]] = "test_camber"

    rest = np.flatnonzero(split == "")
    group = np.full(n, -1)
    group[rest] = twin_groups(X[rest], NEAR_DUP_RMS)
    fam = table.family.to_numpy()
    members = pd.Series(rest).groupby(group[rest]).apply(list)            # group number -> shape indices
    group_family = members.map(lambda m: sorted(pd.Series(fam[m]).mode())[0])   # family most of its shapes belong to
    for fi, f in enumerate(sorted(group_family.unique())):
        ids = group_family.index[group_family == f].to_numpy()
        ids = np.random.default_rng([SEED, 2, fi]).permutation(ids)
        total = sum(len(members[g]) for g in ids)
        quota = {"test": int(round(TEST_FRAC * total)), "val": int(round(VAL_FRAC * total))}
        used = {"test": 0, "val": 0}
        for g in ids:                                     # a group goes to test or val only if it fits whole
            size = len(members[g])
            part = next((p for p in ("test", "val") if used[p] + size <= quota[p]), "train")
            if part != "train":
                used[part] += size
            split[members[g]] = part
    extrap = np.flatnonzero(np.isin(split, ["test_thick", "test_camber"]))       # border shapes with a twin in train
    split[extrap[nearest_rms(X[extrap], X[split == "train"]) < NEAR_DUP_RMS]] = "excluded_buffer"
    return split, group


# =====================================================================================================
# 5. UIUC AIRFOILS - WHY: real, published airfoils are the most convincing simulated test. The hold-out
#    was fixed in gen_new_airfoils.py (20% by a hash of the file name) before any shape was generated
#    from UIUC statistics, so the generated families never used those airfoils.
# =====================================================================================================
def uiuc_shapes():
    if not gna.FILES_CSV.exists():
        raise SystemExit(f"{gna.FILES_CSV} not found. Run gen_new_airfoils.py first.")
    files = pd.read_csv(gna.FILES_CSV)
    files["airfoil"] = files["file"].str.replace(r"\.dat$", "", regex=True)
    usable = files[files.status.isin(["train", "holdout"])]
    names, X = read_shapes([gna.UIUC_DIR / f for f in usable.file])
    table = shape_table(names, X, lambda _: "uiuc")
    table["status"] = table.airfoil.map(dict(zip(usable.airfoil, usable.status)))
    return files, table, X


def name_fraction(name, salt):
    """A number in [0, 1) fixed by the name: the same name always gets the same number (no random state)."""
    return int(hashlib.sha256(f"{salt}:{name}".encode()).hexdigest()[:12], 16) / 16 ** 12


def uiuc_split(uiuc, UX, gen, X):
    """Labels of the usable UIUC airfoils (see the header). Uses only the generated shapes' logical labels."""
    lg = gen.split_logical.to_numpy()
    hold = (uiuc.status == "holdout").to_numpy()
    label = np.where(hold, "test_uiuc", "").astype(object)
    cand = np.flatnonzero(~hold)
    tests = X[np.isin(lg, ["val", "test", "test_thick", "test_camber"])]
    leak = (nearest_rms(UX[cand], tests) < NEAR_DUP_RMS) | (nearest_rms(UX[cand], UX[hold]) < NEAR_DUP_RMS)
    label[cand[leak]] = "excluded_leak"
    rest = cand[~leak]
    group = twin_groups(UX[rest], NEAR_DUP_RMS)
    near_train = nearest_rms(UX[rest], X[lg == "train"]) < NEAR_DUP_RMS
    names = uiuc.airfoil.to_numpy()
    for gi in np.unique(group):
        members = rest[group == gi]
        to_val = name_fraction(min(names[members]), "val_uiuc") < VAL_UIUC_FRAC and not near_train[group == gi].any()
        label[members] = "val_uiuc" if to_val else "uiuc_train"
    return label


# =====================================================================================================
# 6. CASE FLAGS - WHY: some (airfoil, Re) cases hit the XFOIL time limit and have only part of the
#    sweep. They stay in the data, but the later stages must be able to report with and without them.
# =====================================================================================================
def case_flags(log_path):
    """One row per (airfoil, Re): the log line with the most angles (the latest wins a tie, as in the retry pass)."""
    if not log_path.exists():
        print(f"\n{log_path} not found: no case flags written")
        return None
    log = pd.read_csv(log_path)
    log["order"] = np.arange(len(log))
    best = (log.sort_values(["angles_found", "order"]).groupby(["airfoil", "re"], as_index=False).tail(1)
            .sort_values(["airfoil", "re"]))
    out = pd.DataFrame({"airfoil": best.airfoil.to_numpy(), "re": best.re.to_numpy(),
                        "angles_found": best.angles_found.to_numpy(), "timeout": best.timeout.to_numpy().astype(bool)})
    out["family"] = out.airfoil.map(family_of)
    out["no_data"] = out.angles_found == 0
    print(f"\n=== CASE FLAGS from {log_path} ({len(log)} log lines -> {len(out)} cases) ===")
    t = out.groupby("family").agg(cases=("airfoil", "size"), timed_out=("timeout", "sum"), no_data=("no_data", "sum"),
                                  median_angles=("angles_found", "median"))
    print(t.astype({"timed_out": int, "no_data": int}).to_string())
    return out


# =====================================================================================================
# 7. SELF-CHECKS - WHY: the properties claimed in a paper must be verified by the code that made the
#    split, every time it runs. Any FAIL stops the script before files are written.
# =====================================================================================================
def self_checks(gen, X, uiuc, UX):
    lg, rd = gen.split_logical.to_numpy(), gen.split_random.to_numpy()
    ul = uiuc.split_logical.to_numpy()
    u_tr = np.isin(ul, ["uiuc_train", "val_uiuc"])
    train = lg == "train"
    thick, camber = gen.thickness.to_numpy(), np.abs(gen.camber.to_numpy())
    hold = (uiuc.status == "holdout").to_numpy()
    pool = np.isin(lg, ["train", "val", "test"])
    eps = 1e-9
    checks = [
        ("every airfoil is listed exactly once", pd.concat([gen.airfoil, uiuc.airfoil]).is_unique),
        ("random split: every shape has exactly one of train / val / test", bool(np.isin(rd, ["train", "val", "test"]).all())),
        ("logical split: every shape has exactly one label",
         bool(np.isin(lg, ["train", "val", "test", "test_thick", "test_camber", "excluded_leak", "excluded_buffer"]).all())),
        ("logical split: no val / test / test_thick / test_camber shape has a twin in train",
         bool((nearest_rms(X[np.isin(lg, ["val", "test", "test_thick", "test_camber"])], X[train]) >= NEAR_DUP_RMS - eps).all())),
        ("logical split: no training shape is a twin of a held-out UIUC airfoil",
         bool((nearest_rms(X[train], UX[hold]) >= NEAR_DUP_RMS - eps).all())),
        ("logical split: every test_thick shape is thicker than every train / val / test / test_camber shape",
         bool(thick[lg == "test_thick"].min() >= thick[np.isin(lg, ["train", "val", "test", "test_camber"])].max())),
        ("logical split: every test_camber shape is more cambered than every train/val/test shape",
         bool(camber[lg == "test_camber"].min() >= camber[pool].max())),
        ("UIUC test set = the hash hold-out of gen_new_airfoils.py",
         all(gna.is_holdout(n + ".dat", gna.HOLDOUT_FRACTION) for n in uiuc.airfoil[hold])),
        ("UIUC: every usable airfoil has exactly one of test_uiuc / uiuc_train / val_uiuc / excluded_leak",
         bool(np.isin(ul, ["test_uiuc", "uiuc_train", "val_uiuc", "excluded_leak"]).all()) and bool((ul[hold] == "test_uiuc").all())),
        ("UIUC: no uiuc_train / val_uiuc airfoil is a twin of a generated val / test / test_thick / test_camber shape",
         bool((nearest_rms(UX[u_tr], X[np.isin(lg, ["val", "test", "test_thick", "test_camber"])]) >= NEAR_DUP_RMS - eps).all())),
        ("UIUC: no uiuc_train / val_uiuc airfoil is a twin of a test_uiuc airfoil",
         bool((nearest_rms(UX[u_tr], UX[hold]) >= NEAR_DUP_RMS - eps).all())),
        ("UIUC: no val_uiuc airfoil has a twin in training (generated train or uiuc_train)",
         bool((nearest_rms(UX[ul == "val_uiuc"], np.r_[X[train], UX[ul == "uiuc_train"]]) >= NEAR_DUP_RMS - eps).all())),
    ]
    print("\n=== SELF-CHECKS ===")
    for text, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    if not all(ok for _, ok in checks):
        raise SystemExit("A self-check FAILED: no files were written. Send this output to be checked.")


# =====================================================================================================
# 7b. CHECK (--check) - WHY: before data is changed or a model is trained, see exactly what the XFOIL files hold,
#     what the later stages use and what they leave out. Reads only; changes nothing.
# =====================================================================================================
def run_check(scheme="logical"):
    """--check: what the XFOIL files hold, what the later stages use and leave out, how far curves go past stall, the
    trailing-edge gaps, and the thickness / camber ranges per label. Reads only; changes nothing."""
    from ml_cohort import read_contour                     # the shape reader of the models (imported only here)
    print(f"=== data check, split column 'split_{scheme}' (reads only; changes nothing) ===")
    if not SPLITS_CSV.exists():
        raise SystemExit(f"{SPLITS_CSV} not found. Run  py ml_data.py  first.")
    sp = pd.read_csv(SPLITS_CSV)
    label_of, fam_map = dict(zip(sp.airfoil, sp[f"split_{scheme}"])), dict(zip(sp.airfoil, sp.family))
    sources = [("gen", GEN_NPZ, GEN_DIR), ("uiuc", UIUC_NPZ, gna.UIUC_DIR)]
    fam_rows, split_rows, curve_rows, gap_rows = [], [], [], []
    for src, npz, folder in sources:
        files = sorted(folder.glob("*.dat")) if folder.exists() else []
        print(f"\n[{src}] shape files: {folder} ({len(files)} .dat files)")
        if not npz.exists():
            print(f"[{src}] {npz} not found: XFOIL tables below are empty for this source")
            continue
        z = np.load(npz)
        print(f"[{src}] XFOIL file: {npz} (saved {time.strftime('%Y-%m-%d %H:%M', time.localtime(npz.stat().st_mtime))}); "
              f"stored: {', '.join(z.files)}" + (f"; Ncrit {sorted(set(np.unique(z['ncrit']).tolist()))}" if "ncrit" in z.files else ""))
        t = pd.DataFrame({"airfoil": z["airfoil"], "re": z["re"], "alpha": np.round(z["alpha"].astype(np.float64), 2), "cl": z["cl"]})
        t["finite"] = np.isfinite(z["cp"]).all(axis=1)
        t["label"] = t.airfoil.map(label_of).fillna("(not in ml_splits.csv)")
        t["family"] = t.airfoil.map(fam_map).fillna("uiuc" if src == "uiuc" else t.airfoil.map(family_of))
        res_ = sorted(np.unique(t.re).tolist())
        print(f"[{src}] {len(t)} rows, {t.airfoil.nunique()} airfoils; Re {[f'{r:g}' for r in res_]}; angles {t.alpha.min():g} to "
              f"{t.alpha.max():g} deg; rows with non-finite Cp: {int((~t.finite).sum())}")
        t["train"] = t.label.isin(TRAIN_LABELS[src]) & t.finite                    # the rule of ml_cohort.load()
        names = [f.stem for f in files]
        fam_of_file = {n: fam_map.get(n, "uiuc" if src == "uiuc" else family_of(n)) for n in names}
        # ---- airfoils and rows per family
        for fam in sorted(set(fam_of_file.values()) | set(t.family)):
            d = t[t.family == fam]
            fam_rows.append((src, fam, sum(v == fam for v in fam_of_file.values()), int((sp.family == fam).sum()) if src == "gen"
                             else int((sp.source == "uiuc").sum()), d.airfoil.nunique(), len(d), d[d.train].airfoil.nunique(), int(d.train.sum())))
        # ---- airfoils and rows per split label, and what the cohort does with them
        lab_split = sp[sp.source == src][f"split_{scheme}"].value_counts()
        for lab in sorted(set(lab_split.index) | set(t.label)):
            d = t[t.label == lab]
            use = ("TRAINING" if lab in TRAIN_LABELS[src] else "validation (stopping rule, error range, tap counts)"
                   if lab in VAL_LABELS else "testing" if lab in TEST_LABELS[src] else "NOT USED")
            split_rows.append((src, lab, int(lab_split.get(lab, 0)), d.airfoil.nunique(), len(d), use))
        # ---- XFOIL curves per (airfoil, Re)
        g = t.groupby(["airfoil", "re"], sort=False)
        cur = pd.DataFrame({"family": g.family.first(), "n": g.size(), "first": g.alpha.min(), "last": g.alpha.max(),
                            "zero": g.alpha.apply(lambda a: bool((a == 0).any()))})
        cur["a_clmax"] = t.loc[g.cl.idxmax(), ["airfoil", "re", "alpha"]].set_index(["airfoil", "re"]).alpha
        cur["past"] = cur["last"] - cur.a_clmax
        t = t.merge(cur.a_clmax.rename("a_clmax").reset_index(), on=["airfoil", "re"])
        t["beyond"] = t.alpha > t.a_clmax + 2.0 + 1e-9
        for fam in sorted(set(fam_of_file.values()) | set(cur.family)):
            c = cur[cur.family == fam]
            expected = sum(v == fam for v in fam_of_file.values()) * len(res_)
            curve_rows.append((src, fam, expected, len(c), expected - len(c), int((c["first"] > -5 + 1e-9).sum()), int((~c.zero).sum()),
                               float(c.n.median()) if len(c) else np.nan, float(c.past.median()) if len(c) else np.nan,
                               f"{(c.past > 2 + 1e-9).mean():.0%}" if len(c) else "-", int(t.beyond[t.family == fam].sum()),
                               int((c.past <= 0).sum())))
        # ---- trailing-edge gap of the shape files
        gaps, bad, gap_of = {}, [], {}
        for f in files:
            try:
                x, y = read_contour(f)
                gap_of[f.stem] = 100 * np.hypot(x[0] - x[-1], y[0] - y[-1]) / (x.max() - x.min())
                gaps.setdefault(fam_of_file[f.stem], []).append(gap_of[f.stem])
            except Exception as ex:
                bad.append(f"{f.name} ({type(ex).__name__})")
        for fam, v in sorted(gaps.items()):
            v = np.array(v)
            open_ = v[v >= 0.05]
            gap_rows.append((src, fam, len(v), v.min(), np.median(v), v.max(), int((v < 0.05).sum()),
                             np.median(open_) if len(open_) else np.nan))
        big = sorted(((g_, f.stem) for f in files if f.stem in fam_of_file for g_ in [gap_of.get(f.stem, np.nan)] if g_ >= 5.0), reverse=True)
        if big:
            print(f"[{src}] shape files with a trailing-edge gap of 5% of chord or more (not a normal airfoil tail; check them): " +
                  ", ".join(f"{n} {g_:.1f}%" for g_, n in big))
        if bad:
            print(f"[{src}] {len(bad)} shape files could not be read (left out of the gap table): {', '.join(bad[:10])}" +
                  (" ..." if len(bad) > 10 else ""))
        del z
    pd.set_option("display.width", 220)
    print(f"\n=== (1) per family: shape files, XFOIL data, and what TRAINING uses (labels {TRAIN_LABELS['gen'] + TRAIN_LABELS['uiuc']}) ===")
    print(pd.DataFrame(fam_rows, columns=["source", "family", "shape files", "in ml_splits.csv", "airfoils with XFOIL data",
                                          "XFOIL rows", "airfoils in training", "rows in training"]).to_string(index=False))
    print(f"\n=== (2) per split label (column split_{scheme}): airfoils, XFOIL data, and what the cohort and Task A do with them ===")
    print(pd.DataFrame(split_rows, columns=["source", "split label", "airfoils in ml_splits.csv", "airfoils with XFOIL data",
                                            "XFOIL rows", "used for"]).to_string(index=False))
    print("\n=== (3) XFOIL curves, one per (airfoil, Re). expected = shape files x Re values in the file | starts above -5 = low "
          "angles missing |\n past CLmax = last angle minus the angle of the largest CL (the stall rule keeps up to +2 deg) | "
          "rows beyond CLmax + 2 = rows the stall rule would drop |\n CLmax at the last angle = the curve stops before stall ===")
    print(pd.DataFrame(curve_rows, columns=["source", "family", "curves expected", "curves with data", "empty", "starts above -5",
                                            "no 0 deg", "median angles per curve", "median deg past CLmax", "share > 2 deg past",
                                            "rows beyond CLmax + 2", "CLmax at the last angle"]).to_string(index=False))
    print("\n=== (4) trailing-edge gap of the shape files, % of chord (a closed tail is 0; XFOIL often fails on round closed tails) ===")
    print(pd.DataFrame(gap_rows, columns=["source", "family", "files", "min", "median", "max", "below 0.05%",
                                          "median of the open ones"]).round(4).to_string(index=False))
    print("\n=== (5) thickness and |camber| (fraction of chord) per split label: min / median / max; test_thick and test_camber are\n"
          " the thickest and most cambered GENERATED shapes; UIUC training airfoils beyond where they start are counted ===")
    sh = sp.dropna(subset=["thickness"]).assign(camber=lambda d: d.camber.abs())
    lab_col = f"split_{scheme}"
    t5 = sh.groupby(["source", lab_col]).agg(airfoils=("airfoil", "size"),
                                             thickness=("thickness", lambda v: f"{v.min():.3f} / {v.median():.3f} / {v.max():.3f}"),
                                             camber=("camber", lambda v: f"{v.min():.3f} / {v.median():.3f} / {v.max():.3f}"))
    print(t5.to_string())
    g_ = sh[sh.source == "gen"]
    tr_u = sh[(sh.source == "uiuc") & sh[lab_col].isin(TRAIN_LABELS["uiuc"] + VAL_LABELS)]
    if (g_[lab_col] == "test_thick").any() and len(tr_u):
        t_min, c_min = g_[g_[lab_col] == "test_thick"].thickness.min(), g_[g_[lab_col] == "test_camber"].camber.min()
        print(f"UIUC training / validation airfoils at least as thick as the thinnest test_thick shape ({t_min:.3f}): "
              f"{int((tr_u.thickness >= t_min).sum())}; at least as cambered as the least cambered test_camber shape ({c_min:.3f}): "
              f"{int((tr_u.camber >= c_min).sum())}")


# =====================================================================================================
# 8. MAIN
# =====================================================================================================
def main():
    ap = argparse.ArgumentParser(description="Audit the XFOIL data and write the train/val/test splits.")
    ap.add_argument("--skip-audit", action="store_true", help="make the splits without reading the XFOIL result files")
    ap.add_argument("--check", action="store_true", help="what the XFOIL files hold and what training uses (reads only)")
    ap.add_argument("--scheme", choices=["logical", "random"], default="logical", help="split column for --check")
    args = ap.parse_args()
    if args.check:
        return run_check(args.scheme)
    gen_rows = uiuc_rows = None
    if not args.skip_audit:
        gen_rows = audit("gen", GEN_NPZ, family_of)
        uiuc_rows = audit("uiuc", UIUC_NPZ, lambda _: "uiuc")

    # ---- shapes
    files = sorted(GEN_DIR.glob("*.dat"))
    if not files:
        raise SystemExit(f"no .dat files in {GEN_DIR}")
    names, X = read_shapes(files)
    gen = shape_table(names, X, family_of)
    ufiles, uiuc, UX = uiuc_shapes()
    hold = (uiuc.status == "holdout").to_numpy()
    print(f"\n{len(gen)} generated shapes and {len(uiuc)} usable UIUC airfoils read ({int(hold.sum())} held out)")

    # ---- the two schemes
    gen["nearest_uiuc_test_rms"] = nearest_rms(X, UX[hold])
    leak = (gen.nearest_uiuc_test_rms < NEAR_DUP_RMS).to_numpy()
    gen["split_random"] = random_split(gen)
    gen["split_logical"], gen["group"] = logical_split(gen, X, leak)
    gen["group_size"] = gen.groupby("group").airfoil.transform("size").where(gen.group >= 0, 0)
    for scheme in ("random", "logical"):
        train = (gen[f"split_{scheme}"] == "train").to_numpy()
        d = nearest_rms(X, X[train])
        gen[f"nearest_{scheme}_train_rms"] = np.where(train, np.nan, d)
        gen[f"twin_in_{scheme}_train"] = ~train & (d < NEAR_DUP_RMS)
        uiuc[f"nearest_{scheme}_train_rms"] = np.where(hold, nearest_rms(UX, X[train]), np.nan)
        uiuc[f"twin_in_{scheme}_train"] = hold & (uiuc[f"nearest_{scheme}_train_rms"] < NEAR_DUP_RMS)
    uiuc["split_random"] = uiuc["split_logical"] = uiuc_split(uiuc, UX, gen, X)
    self_checks(gen, X, uiuc, UX)

    # ---- one table for all airfoils
    gen["source"], uiuc["source"] = "gen", "uiuc"
    excl = ufiles[~ufiles.status.isin(["train", "holdout"])]
    excluded = pd.DataFrame({"airfoil": excl.airfoil, "source": "uiuc", "family": "uiuc", "split_random": "excluded",
                             "split_logical": "excluded", "note": (excl.status + ": " + excl.detail.fillna("")).str.strip(": ")})
    out = pd.concat([gen, uiuc, excluded], ignore_index=True)
    if gen_rows is not None:
        rows = pd.concat([gen_rows.groupby("airfoil").size(), uiuc_rows.groupby("airfoil").size()])
        out["xfoil_rows"] = out.airfoil.map(rows).fillna(0).astype(int)
        in_data = set(gen_rows.airfoil) | set(uiuc_rows.airfoil)
        orphans = sorted(in_data - set(out.airfoil))
        print(f"\nairfoils with XFOIL rows but no usable shape file ({len(orphans)}): {orphans[:10]}")
        no_rows = out[(out.xfoil_rows == 0) & ~out.split_logical.eq("excluded")]
        print(f"airfoils in the split with no XFOIL rows ({len(no_rows)}): gen {list(no_rows[no_rows.source == 'gen'].airfoil)[:10]}, "
              f"uiuc {int((no_rows.source == 'uiuc').sum())}")
    cols = ["airfoil", "source", "family", "thickness", "camber", "split_random", "split_logical", "group", "group_size",
            "twin_in_random_train", "nearest_random_train_rms", "twin_in_logical_train", "nearest_logical_train_rms",
            "nearest_uiuc_test_rms", "xfoil_rows", "note"]
    out = out.reindex(columns=cols)
    out[["group", "group_size", "xfoil_rows"]] = out[["group", "group_size", "xfoil_rows"]].astype("Int64")
    num = ["thickness", "camber", "nearest_random_train_rms", "nearest_logical_train_rms", "nearest_uiuc_test_rms"]
    out[num] = out[num].round(6)

    # ---- report
    g = out[out.source == "gen"]
    print("\n=== split_random (generated shapes per family) ===")
    print(pd.crosstab(g.family, g.split_random, margins=True).to_string())
    print("\n=== split_logical (generated shapes per family) ===")
    print(pd.crosstab(g.family, g.split_logical, margins=True).to_string())
    print(f"\nshapes outside train that have a twin (closer than {NEAR_DUP_RMS} chord) in train, per family:")
    twins = pd.DataFrame({
        "random: val+test": g[g.split_random.isin(["val", "test"])].groupby("family").size(),
        "random: with twin": g[g.twin_in_random_train.astype(bool)].groupby("family").size(),
        "logical: val+test": g[g.split_logical.isin(["val", "test"])].groupby("family").size(),
        "logical: with twin": g[g.split_logical.isin(["val", "test"]) & g.twin_in_logical_train.astype(bool)].groupby("family").size(),
        "logical: extrap sets": g[g.split_logical.isin(["test_thick", "test_camber"])].groupby("family").size(),
        "extrap: with twin": g[g.split_logical.isin(["test_thick", "test_camber"]) & g.twin_in_logical_train.astype(bool)].groupby("family").size(),
        "excluded_buffer": g[g.split_logical == "excluded_buffer"].groupby("family").size(),
    }).reindex(sorted(g.family.unique())).fillna(0).astype(int)
    print(twins.to_string())
    big = g[g.group >= 0].groupby("family").group_size.max()
    print("largest twin group per family (logical split):", big.astype(int).to_dict())
    u = out[out.source == "uiuc"]
    print(f"\nUIUC: test_uiuc {int((u.split_logical == 'test_uiuc').sum())}, uiuc_train {int((u.split_logical == 'uiuc_train').sum())}, "
          f"val_uiuc {int((u.split_logical == 'val_uiuc').sum())}, excluded_leak {int((u.split_logical == 'excluded_leak').sum())} "
          f"(twins of a generated test shape or of a test_uiuc airfoil), excluded (unusable files) "
          f"{int((u.split_logical == 'excluded').sum())}; test_uiuc airfoils with a twin in train: "
          f"random scheme {int(u.twin_in_random_train.fillna(False).astype(bool).sum())}, logical scheme {int(u.twin_in_logical_train.fillna(False).astype(bool).sum())}")
    print(f"generated shapes excluded as twins of held-out UIUC airfoils: {int(leak.sum())} "
          f"{g[g.split_logical == 'excluded_leak'].family.value_counts().to_dict()}")
    ut = u[u.split_logical.isin(["uiuc_train", "val_uiuc"])]
    t_min = g[g.split_logical == "test_thick"].thickness.min()
    c_min = g[g.split_logical == "test_camber"].camber.abs().min()
    print(f"UIUC training + validation airfoils at least as thick as the thinnest test_thick shape ({t_min:.4f}): "
          f"{int((ut.thickness >= t_min).sum())}; at least as cambered as the least cambered test_camber shape ({c_min:.4f}): "
          f"{int((ut.camber.abs() >= c_min).sum())} (kept in training: test_thick / test_camber test beyond the GENERATED shapes)")
    if gen_rows is not None:
        for scheme in ("random", "logical"):
            lab = gen_rows.airfoil.map(dict(zip(g.airfoil, g[f"split_{scheme}"])))
            t = gen_rows.groupby(lab).agg(rows=("alpha", "size"), at_re_holdout=("re", lambda r: int((r == RE_HOLDOUT).sum())))
            print(f"\nXFOIL rows per split_{scheme} label (at_re_holdout = rows at Re {RE_HOLDOUT:g}):\n" + t.to_string())

    # ---- files
    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SPLITS_CSV, index=False)
    meta = {
        "settings": {"SEED": SEED, "TRAIN_FRAC": TRAIN_FRAC, "VAL_FRAC": VAL_FRAC, "TEST_FRAC": TEST_FRAC,
                     "EXTRAP_FRAC": EXTRAP_FRAC, "VAL_UIUC_FRAC": VAL_UIUC_FRAC, "NEAR_DUP_RMS": NEAR_DUP_RMS, "RE_HOLDOUT": RE_HOLDOUT,
                     "UIUC_HOLDOUT_FRACTION": gna.HOLDOUT_FRACTION, "points_per_surface": gna.NPTS},
        "counts": {"split_random": g.split_random.value_counts().to_dict(), "split_logical": g.split_logical.value_counts().to_dict(),
                   "uiuc": u.split_logical.value_counts().to_dict()},
        "airfoil_list_sha256": hashlib.sha256("\n".join(sorted(out.airfoil)).encode()).hexdigest(),
        "splits_csv_sha256": hashlib.sha256(SPLITS_CSV.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__},
    }
    META_JSON.write_text(json.dumps(meta, indent=2))
    print(f"\nsaved: {SPLITS_CSV} ({len(out)} airfoils) and {META_JSON}")
    flags = case_flags(GEN_LOG)
    if flags is not None:
        flags.to_csv(FLAGS_CSV, index=False)
        print(f"saved: {FLAGS_CSV} ({len(flags)} cases)")


if __name__ == "__main__":
    main()