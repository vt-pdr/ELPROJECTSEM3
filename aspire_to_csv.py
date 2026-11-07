"""Convert ASPIRE Cp files into one long-format CSV (one row per tap per case), then summarise it.

Usage:  py aspire_to_csv.py              -> convert (if needed) and print the summary
        py aspire_to_csv.py --max-mach 0.3 --rebuild
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ASPIRE = Path("data/aspire_repo/ASPIRE/Airfoils")
OUT = Path("data/aspire_cp.csv")
SUMMARY = Path("data/aspire_summary.csv")
PAT = re.compile(r"_A(m?[\d.]+)_M([\d.]+)_Re([\d.eE+]+?)_")


def parse_name(name):
    m = PAT.search(name)
    if not m:
        return None
    a, mach, re_ = m.groups()
    alpha = -float(a[1:]) if a.startswith("m") else float(a)
    return alpha, float(mach), float(re_)


def convert():
    rows, skipped = [], 0
    files = sorted(p for p in ASPIRE.rglob("*.csv") if "coordinates" not in p.name)
    for case_id, p in enumerate(files):
        info = parse_name(p.name)
        if info is None:
            skipped += 1
            continue
        try:
            with open(p, encoding="utf-8-sig") as fh:
                has_header = fh.readline().lstrip().startswith(",")  # ",<Mach>" row
            d = (pd.read_csv(p, header=None, skiprows=int(has_header), usecols=[0, 1])
                 .apply(pd.to_numeric, errors="coerce").dropna())
        except Exception:
            skipped += 1
            continue
        if len(d) < 5:
            skipped += 1
            continue
        x, cp = d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
        le = int(np.argmin(x))  # order is upper TE -> LE -> lower TE
        surf = np.where(np.arange(len(x)) <= le, "top", "bottom")
        rows.append(pd.DataFrame({
            "case": case_id, "airfoil": p.relative_to(ASPIRE).parts[0], "source": p.parent.name,
            "alpha": info[0], "mach": info[1], "re": info[2],
            "surface": surf, "x": x, "cp": cp}))
    out = pd.concat(rows, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    g = out.groupby("case")
    print(f"{out.case.nunique()} cases, {out.airfoil.nunique()} airfoils, {skipped} files skipped -> {OUT}")
    print("taps per case: min %d median %d max %d" % (g.size().min(), g.size().median(), g.size().max()))
    return out


def summarise(df, max_mach):
    """Per (airfoil, source) group: cases, Re, alpha and tap ranges for Mach <= max_mach."""
    low = df[df["mach"] <= max_mach]
    cases = low.groupby("case").agg(airfoil=("airfoil", "first"), source=("source", "first"),
                                    alpha=("alpha", "first"), re=("re", "first"),
                                    top=("surface", lambda s: (s == "top").sum()),
                                    bottom=("surface", lambda s: (s == "bottom").sum()))
    s = (cases.groupby(["airfoil", "source"])
         .agg(cases=("alpha", "size"), re_min=("re", "min"), re_max=("re", "max"),
              alpha_min=("alpha", "min"), alpha_max=("alpha", "max"),
              top_taps=("top", "median"), bottom_taps=("bottom", "median"))
         .reset_index().sort_values("cases", ascending=False))
    s.to_csv(SUMMARY, index=False)

    print(f"\n=== Mach <= {max_mach:g}: {len(cases)} cases, {cases['airfoil'].nunique()} airfoils, "
          f"{len(s)} airfoil/source groups ===")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(s.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    bins = [0, 1e5, 5e5, 1e6, 3e6, 1e7, np.inf]
    labels = ["<1e5", "1e5-5e5", "5e5-1e6", "1e6-3e6", "3e6-1e7", ">1e7"]
    print("\ncases by Re:", pd.cut(cases["re"], bins, labels=labels, right=False)
          .value_counts().reindex(labels).to_dict())
    a_labels = ["<-5", "-5..0", "0..5", "5..10", "10..15", "15..20", ">=20"]
    print("cases by alpha:", pd.cut(cases["alpha"], [-90, -5, 0, 5, 10, 15, 20, 90], labels=a_labels,
                                    right=False).value_counts().reindex(a_labels).to_dict())
    print(f"cases with < 5 taps on a surface: {((cases['top'] < 5) | (cases['bottom'] < 5)).sum()}")
    print(f"saved summary -> {SUMMARY}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-mach", type=float, default=0.3, help="Mach limit for the summary")
    ap.add_argument("--rebuild", action="store_true", help="re-convert even if the CSV exists")
    a = ap.parse_args()
    df = convert() if a.rebuild or not OUT.exists() else pd.read_csv(OUT)
    summarise(df, a.max_mach)


main()