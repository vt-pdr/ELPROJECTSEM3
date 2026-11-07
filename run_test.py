"""Per-family XFOIL test. Run this BEFORE run_full.py.

What it does
 1. Reads data/airfoils_gen (the merged set: NACA + joukowski, ellipse, plate, cst, g2aero).
 2. From EACH family it picks n shapes (default 4): the thinnest, the thickest, the most cambered,
    and then random ones (fixed seed, so the same shapes every time). Thin plates are therefore always tested.
 3. Runs each shape at every Reynolds number with the SAME code as run_full.py (xfoil_core.run_case).
 4. Prints one line per case, then a table per family and Reynolds number, and a rough time estimate
    for the full run.
 5. Saves data/xfoil_out/test/family_test.csv. Nothing else is written; the real results are not touched.

Run:  .\\.venv\\Scripts\\python.exe run_test.py
      .\\.venv\\Scripts\\python.exe run_test.py --n 6 --re 1e5 5e5
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from xfoil_core import (ALPHAS, DEFAULT_NCRIT, DEFAULT_RE, MAX_WORKERS, SOURCES, TEST_OUT_DIR,
                        XFOIL, fmt_time, run_case)

GEN = SOURCES["gen"]                                  # data/airfoils_gen
NEW_PARAMS = Path("data/airfoils_new_params.csv")     # family, name, thickness, camber (5 new families)
NACA_PARAMS = Path("data/gen_params.csv")             # airfoil, m (camber), p, t (thickness) (NACA)
OUT_CSV = TEST_OUT_DIR / "family_test.csv"
SEED = 0


def load_shapes() -> pd.DataFrame:
    """One table: family, name, thickness, camber for every shape that has a parameter row."""
    new = pd.read_csv(NEW_PARAMS, usecols=["family", "name", "thickness", "camber"])
    naca = pd.read_csv(NACA_PARAMS).rename(columns={"airfoil": "name", "t": "thickness", "m": "camber"})
    naca["family"] = "naca"
    return pd.concat([naca[["family", "name", "thickness", "camber"]], new], ignore_index=True)


def pick(df: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """thinnest, thickest, most cambered (each only once), then random ones, up to n shapes."""
    chosen, why = [], {}
    for idx, label in ((df.thickness.idxmin(), "thinnest"), (df.thickness.idxmax(), "thickest"),
                       (df.camber.abs().idxmax(), "most cambered")):
        if idx not in why:
            chosen.append(idx)
            why[idx] = label
    rest = [i for i in df.index if i not in why]
    rng.shuffle(rest)
    for idx in rest:
        chosen.append(idx)
        why[idx] = "random"
    out = df.loc[chosen[:n]].copy()
    out["why"] = [why[i] for i in out.index]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="shapes per family (default 4)")
    ap.add_argument("--re", nargs="+", type=float, default=list(DEFAULT_RE), help="Reynolds numbers")
    ap.add_argument("--ncrit", type=float, default=DEFAULT_NCRIT)
    a = ap.parse_args()
    if not Path(XFOIL).exists():
        raise SystemExit(f"XFOIL not found at {XFOIL}")

    shapes = load_shapes()
    have = shapes.name.map(lambda n: (GEN / f"{n}.dat").exists())
    if (~have).any():
        print(f"WARNING: {int((~have).sum())} shapes in the parameter files have no .dat in {GEN}, skipped: "
              f"{', '.join(shapes.name[~have].head(5))} ...")
    shapes = shapes[have]
    n_files = len(list(GEN.glob("*.dat")))
    print(f"{GEN}: {n_files} .dat files; {len(shapes)} have parameters and can be picked "
          f"({n_files - len(shapes)} without parameters are not testable here)")

    rng = np.random.default_rng(SEED)
    picked = pd.concat([pick(df, a.n, rng) for _, df in shapes.groupby("family", sort=False)])
    jobs = [(GEN / f"{r.name}.dat", re, a.ncrit) for r in picked.itertuples() for re in a.re]
    meta = [(r.family, r.name, r.thickness, r.camber, r.why, re) for r in picked.itertuples() for re in a.re]
    print(f"\nTesting {len(picked)} shapes ({picked.family.nunique()} families) x {len(a.re)} Re = {len(jobs)} cases, "
          f"{len(ALPHAS)} angles each, {MAX_WORKERS} workers. Re: {[f'{r:g}' for r in a.re]}  Ncrit: {a.ncrit:g}\n")

    records, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for i, ((fam, name, t, c, why, re), (rows, note, timed_out)) in enumerate(
                zip(meta, ex.map(run_case, jobs, chunksize=1)), 1):
            alphas = [r[0] for r in rows]
            records.append(dict(family=fam, name=name, why=why, thickness=round(float(t), 4),
                                camber=round(float(c), 4), re=re, converged=len(rows), possible=len(ALPHAS),
                                alpha_min=min(alphas) if alphas else np.nan,
                                alpha_max=max(alphas) if alphas else np.nan,
                                timed_out=bool(timed_out), note=note))
            print(f"[{i:>3}/{len(jobs)}] {fam:<9} {name:<16} {why:<13} t={t:.3f} camber={c:+.3f} Re={re:<7g} "
                  f"{len(rows):>2}/{len(ALPHAS)} angles"
                  + (f"  alpha {min(alphas):g}..{max(alphas):g}" if alphas else "  NONE")
                  + ("  TIMEOUT" if timed_out else "") + f"   {fmt_time(time.time() - t0)}", flush=True)
    wall = time.time() - t0

    df = pd.DataFrame(records)
    TEST_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    df["pct"] = 100.0 * df.converged / df.possible
    print("\nAverage % of the 71 angles that converged, per family and Reynolds number:")
    print(df.pivot_table(index="family", columns="re", values="pct", aggfunc="mean").round(0).to_string())
    print("\nCases with NO converged angle at all, per family:")
    print(df.assign(zero=df.converged == 0).groupby("family").zero.sum().to_string())
    bad = df[df.converged == 0]
    for r in bad.head(10).itertuples():
        print(f"  {r.name} Re={r.re:g}: {r.note}")
    full_cases = n_files * len(a.re)
    print(f"\nTest took {fmt_time(wall)} for {len(jobs)} cases ({wall / len(jobs):.1f} s per case, all workers together).")
    print(f"ROUGH estimate for the full run of {full_cases} cases: {fmt_time(wall / len(jobs) * full_cases)} "
          f"(the test shapes are the extreme ones, so treat this as a guess).")
    print(f"Saved: {OUT_CSV}")


if __name__ == "__main__":  # required for multiprocessing on Windows
    main()
