"""ml_data_tunnel.py - the splits of ml_data.py PLUS the tunnel foils as a new test label. ml_data.py itself is not changed.

Run:   py ml_data_tunnel.py

WHY: the foil of the RVCE tunnel (NACA 66(2)-015) must be a test shape. The training set held a twin of it (g2aero_0616,
0.00025 chord RMS away, closer than the 0.001 'same shape' limit of ml_data.py). This script makes the same splits as
ml_data.py (it calls the same functions with the same settings, so every other label comes out identical), then gives
the twins of the tunnel foils the label test_tunnel. Nothing else is touched: no XFOIL result, no shape file, no other label,
and data\\ml_splits.csv (the old splits) is NOT overwritten.

What it does, in order:
  1. reads the generated shapes, the UIUC airfoils and the tunnel foil(s) in TUNNEL_FOILS;
  2. builds both split columns exactly as ml_data.py does and runs ml_data.py's own self-checks on them;
  3. every generated 'train' shape, and every UIUC 'uiuc_train' / 'val_uiuc' airfoil, closer than NEAR_DUP_RMS to a tunnel foil
     becomes test_tunnel (both split columns); the reason is written in column note;
  4. checks that only those rows changed against the plain split, and that no training shape is a twin of a tunnel foil;
  5. writes data\\ml_splits_tunnel.csv and data\\ml_splits_tunnel_meta.json (same columns as ml_splits.csv).
test_tunnel is not in ml_data.TEST_LABELS, so ml_cohort.py neither trains on it nor scores it (as excluded_leak).
To retrain on these labels, ml_splits_tunnel.csv has to be the file the model reads (see the instructions that came with it).
Needs gen_new_airfoils.py and ml_data.py in the same folder (unchanged).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import gen_new_airfoils as gna
import ml_data as md

TUNNEL_FOILS = (Path("data/naca662015.dat"),)        # foils of the RVCE tunnel: test shapes, never trained on (NACA 66(2)-015)
LABEL = "test_tunnel"
OUT_CSV = Path("data/ml_splits_tunnel.csv")
OUT_META = Path("data/ml_splits_tunnel_meta.json")
OLD_CSV = md.SPLITS_CSV                              # data\ml_splits.csv, read only (for the xfoil_rows column)


def tunnel_shapes():
    """-> (names, TX): the tunnel foils on the common grid; stops if a file is missing or unreadable."""
    missing = [p for p in TUNNEL_FOILS if not p.exists()]
    if missing:
        raise SystemExit(f"tunnel foil file(s) not found: {[str(p) for p in missing]}. Put the coordinate file there "
                         f"(or change TUNNEL_FOILS at the top of ml_data_tunnel.py).")
    names, TX = md.read_shapes(list(TUNNEL_FOILS))
    if len(names) != len(TUNNEL_FOILS):
        raise SystemExit("a tunnel foil file could not be read (see above): no files were written")
    return names, TX


def relabel_twins(names, TX, gen, X, uiuc, UX):
    """Label LABEL on every generated 'train' shape and every UIUC 'uiuc_train' / 'val_uiuc' airfoil that is a twin (closer
    than NEAR_DUP_RMS) of a tunnel foil, in both split columns, with the reason in column 'note'. Prints the three nearest
    shapes of each source for every tunnel foil. Changes no other label."""
    gen["note"], uiuc["note"] = None, None
    for k, name in enumerate(names):
        d_g, d_u = md.nearest_rms(X, TX[k:k + 1]), md.nearest_rms(UX, TX[k:k + 1])
        print(f"\ntunnel foil {name}: nearest generated shapes " +
              ", ".join(f"{gen.airfoil[i]} {d_g[i]:.5f}" for i in np.argsort(d_g)[:3]) + "; nearest UIUC airfoils " +
              ", ".join(f"{uiuc.airfoil[i]} {d_u[i]:.5f}" for i in np.argsort(d_u)[:3]))
        twin_g, twin_u = d_g < md.NEAR_DUP_RMS, d_u < md.NEAR_DUP_RMS
        moved_g = twin_g & (gen.split_logical == "train").to_numpy()
        moved_u = twin_u & uiuc.split_logical.isin(["uiuc_train", "val_uiuc"]).to_numpy()
        for col in ("split_random", "split_logical"):
            gen.loc[twin_g & (gen[col] == "train").to_numpy(), col] = LABEL
            uiuc.loc[twin_u & uiuc[col].isin(["uiuc_train", "val_uiuc"]).to_numpy(), col] = LABEL
        for i in np.flatnonzero(moved_g):
            gen.loc[i, "note"] = f"twin of tunnel foil {name} (RMS {d_g[i]:.5f}): relabelled {LABEL} (not trained on)"
        for i in np.flatnonzero(moved_u):
            uiuc.loc[i, "note"] = f"twin of tunnel foil {name} (RMS {d_u[i]:.5f}): relabelled {LABEL} (not trained on)"
        others = [(gen.airfoil[i], gen.split_logical[i], round(float(d_g[i]), 6)) for i in np.flatnonzero(twin_g & ~moved_g)]
        others += [(uiuc.airfoil[i], uiuc.split_logical[i], round(float(d_u[i]), 6)) for i in np.flatnonzero(twin_u & ~moved_u)]
        print(f"  twins of {name} relabelled {LABEL}: generated {int(moved_g.sum())} ({list(gen.airfoil[moved_g])}), "
              f"UIUC {int(moved_u.sum())} ({list(uiuc.airfoil[moved_u])}); twins that were not in training (left as they are): {others}")


def main():
    # ---- shapes and the plain splits: the same calls, in the same order, as md.main()
    files = sorted(md.GEN_DIR.glob("*.dat"))
    if not files:
        raise SystemExit(f"no .dat files in {md.GEN_DIR}")
    names, X = md.read_shapes(files)
    gen = md.shape_table(names, X, md.family_of)
    ufiles, uiuc, UX = md.uiuc_shapes()
    hold = (uiuc.status == "holdout").to_numpy()
    print(f"{len(gen)} generated shapes and {len(uiuc)} usable UIUC airfoils read ({int(hold.sum())} held out)")
    gen["nearest_uiuc_test_rms"] = md.nearest_rms(X, UX[hold])
    leak = (gen.nearest_uiuc_test_rms < md.NEAR_DUP_RMS).to_numpy()
    gen["split_random"] = md.random_split(gen)
    gen["split_logical"], gen["group"] = md.logical_split(gen, X, leak)
    gen["group_size"] = gen.groupby("group").airfoil.transform("size").where(gen.group >= 0, 0)
    uiuc["split_random"] = uiuc["split_logical"] = md.uiuc_split(uiuc, UX, gen, X)
    for scheme in ("random", "logical"):              # the plain twin columns, only for the self-checks of ml_data.py
        train = (gen[f"split_{scheme}"] == "train").to_numpy()
        d = md.nearest_rms(X, X[train])
        gen[f"nearest_{scheme}_train_rms"] = np.where(train, np.nan, d)
        gen[f"twin_in_{scheme}_train"] = ~train & (d < md.NEAR_DUP_RMS)
        uiuc[f"nearest_{scheme}_train_rms"] = np.where(hold, md.nearest_rms(UX, X[train]), np.nan)
        uiuc[f"twin_in_{scheme}_train"] = hold & (uiuc[f"nearest_{scheme}_train_rms"] < md.NEAR_DUP_RMS)
    md.self_checks(gen, X, uiuc, UX)                  # ml_data.py's own checks, on the plain split (stops on a FAIL)
    plain = (gen.split_random.copy(), gen.split_logical.copy(), uiuc.split_logical.copy())

    # ---- the tunnel foils
    tnames, TX = tunnel_shapes()
    relabel_twins(tnames, TX, gen, X, uiuc, UX)
    for scheme in ("random", "logical"):              # twin columns again, now without the twins of the tunnel foils in train
        train = (gen[f"split_{scheme}"] == "train").to_numpy()
        d = md.nearest_rms(X, X[train])
        gen[f"nearest_{scheme}_train_rms"] = np.where(train, np.nan, d)
        gen[f"twin_in_{scheme}_train"] = ~train & (d < md.NEAR_DUP_RMS)
        uiuc[f"nearest_{scheme}_train_rms"] = np.where(hold, md.nearest_rms(UX, X[train]), np.nan)
        uiuc[f"twin_in_{scheme}_train"] = hold & (uiuc[f"nearest_{scheme}_train_rms"] < md.NEAR_DUP_RMS)
    ch_r, ch_l = (gen.split_random != plain[0]).to_numpy(), (gen.split_logical != plain[1]).to_numpy()
    changed_g, changed_u = ch_r | ch_l, (uiuc.split_logical != plain[2]).to_numpy()
    eps = 1e-9
    uil = uiuc.split_logical.to_numpy()
    checks = [
        ("only twins of a tunnel foil changed their label, and only from train (generated) or uiuc_train / val_uiuc (UIUC)",
         bool((md.nearest_rms(X[changed_g], TX) < md.NEAR_DUP_RMS).all()
              and (md.nearest_rms(UX[changed_u], TX) < md.NEAR_DUP_RMS).all()
              and (plain[0][ch_r] == "train").all() and (plain[1][ch_l] == "train").all()
              and np.isin(plain[2][changed_u], ["uiuc_train", "val_uiuc"]).all()
              and (gen.split_random[ch_r] == LABEL).all() and (gen.split_logical[ch_l] == LABEL).all()
              and (uiuc.split_logical[changed_u] == LABEL).all())),
        ("no generated train shape (either split column) and no uiuc_train / val_uiuc airfoil is a twin of a tunnel foil",
         bool((md.nearest_rms(X[(gen.split_logical == "train").to_numpy() | (gen.split_random == "train").to_numpy()], TX)
               >= md.NEAR_DUP_RMS - eps).all()
              and (md.nearest_rms(UX[np.isin(uil, ["uiuc_train", "val_uiuc"])], TX) >= md.NEAR_DUP_RMS - eps).all())),
    ]
    print("\n=== TUNNEL CHECKS ===")
    for text, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    if not all(ok for _, ok in checks):
        raise SystemExit("A tunnel check FAILED: no files were written. Send this output to be checked.")

    # ---- one table, the same columns as ml_splits.csv
    gen["source"], uiuc["source"] = "gen", "uiuc"
    excl = ufiles[~ufiles.status.isin(["train", "holdout"])]
    excluded = pd.DataFrame({"airfoil": excl.airfoil, "source": "uiuc", "family": "uiuc", "split_random": "excluded",
                             "split_logical": "excluded", "note": (excl.status + ": " + excl.detail.fillna("")).str.strip(": ")})
    out = pd.concat([gen, uiuc, excluded], ignore_index=True)
    if OLD_CSV.exists():
        out["xfoil_rows"] = out.airfoil.map(pd.read_csv(OLD_CSV, usecols=["airfoil", "xfoil_rows"]).set_index("airfoil").xfoil_rows)
        print(f"\nxfoil_rows copied from {OLD_CSV} (read only); airfoils without a value: {int(out.xfoil_rows.isna().sum())}")
    else:
        rows = pd.concat([md.audit("gen", md.GEN_NPZ, md.family_of).groupby("airfoil").size(),
                          md.audit("uiuc", md.UIUC_NPZ, lambda _: "uiuc").groupby("airfoil").size()])
        out["xfoil_rows"] = out.airfoil.map(rows).fillna(0)
    cols = ["airfoil", "source", "family", "thickness", "camber", "split_random", "split_logical", "group", "group_size",
            "twin_in_random_train", "nearest_random_train_rms", "twin_in_logical_train", "nearest_logical_train_rms",
            "nearest_uiuc_test_rms", "xfoil_rows", "note"]
    out = out.reindex(columns=cols)
    out[["group", "group_size", "xfoil_rows"]] = out[["group", "group_size", "xfoil_rows"]].astype("Int64")
    num = ["thickness", "camber", "nearest_random_train_rms", "nearest_logical_train_rms", "nearest_uiuc_test_rms"]
    out[num] = out[num].round(6)

    g, u = out[out.source == "gen"], out[out.source == "uiuc"]
    print("\n=== split_logical (generated shapes per family) ===")
    print(pd.crosstab(g.family, g.split_logical, margins=True).to_string())
    print("\nUIUC labels:", u.split_logical.value_counts().to_dict())
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    meta = {
        "script": "ml_data_tunnel.py", "tunnel_foils": [str(p) for p in TUNNEL_FOILS], "label": LABEL,
        "settings": {"SEED": md.SEED, "NEAR_DUP_RMS": md.NEAR_DUP_RMS, "EXTRAP_FRAC": md.EXTRAP_FRAC, "VAL_UIUC_FRAC": md.VAL_UIUC_FRAC},
        "relabelled": {"generated": list(gen.airfoil[changed_g]), "uiuc": list(uiuc.airfoil[changed_u])},
        "counts": {"split_random": g.split_random.value_counts().to_dict(), "split_logical": g.split_logical.value_counts().to_dict(),
                   "uiuc": u.split_logical.value_counts().to_dict()},
        "splits_csv_sha256": hashlib.sha256(OUT_CSV.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    print(f"\nsaved: {OUT_CSV} ({len(out)} airfoils) and {OUT_META}. The old {OLD_CSV} was not changed.")


if __name__ == "__main__":
    main()