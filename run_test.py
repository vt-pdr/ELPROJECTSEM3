"""Per-family XFOIL test. Run this BEFORE run_full.py.

What it does
 1. Reads data/airfoils_gen (the merged set: NACA + joukowski, ellipse, plate, cst, g2aero).
 2. From EACH family it picks n shapes (default 4): the thinnest, the thickest, the most cambered,
    and then random ones (fixed seed, so the same shapes every time). Thin plates are therefore always tested.
 3. Runs each shape at every Reynolds number with the SAME code as run_full.py (xfoil_core.run_case).
 4. Prints one line per case, then a table per family and Reynolds number, and a rough time estimate
    for the full run.
 5. Saves data/xfoil_out/test/family_test.csv (now with a nose_deg column) and nose_angles.csv (nose_deg of EVERY
    shape in data/airfoils_gen). Nothing else is written; the real results are not touched.

nose_deg = sharpest corner at the nose, in degrees, after redrawing each shape with 80 panels per surface. It is OUR
measure and is not the number XFOIL prints, so do not compare it with XFOIL's own corner-angle figures. Bigger = sharper.
--spread picks the n shapes of each family evenly from the roundest to the sharpest nose, to see where XFOIL stops
converging.

Run:  .\\.venv\\Scripts\\python.exe run_test.py
      .\\.venv\\Scripts\\python.exe run_test.py --n 6 --re 1e5 5e5
      py run_test.py --spread --n 8 --re 2e5
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from xfoil_core import (ALPHAS, DEFAULT_NCRIT, DEFAULT_RE, MAX_WORKERS, SOURCES, TEST_OUT_DIR,
                        XFOIL, fmt_time, run_case)

GEN = SOURCES["gen"]                                  # data/airfoils_gen
NEW_PARAMS = Path("data/airfoils_new_params.csv")     # family, name, thickness, camber (5 new families)
NACA_PARAMS = Path("data/gen_params.csv")             # airfoil, m (camber), p, t (thickness) (NACA)
OUT_CSV = TEST_OUT_DIR / "family_test.csv"
SEED = 0
NOSE_PANELS = 80                                       # panels per surface for the nose measure
NOSE_CSV = TEST_OUT_DIR / "nose_angles.csv"


def nose_deg(path: Path) -> float:
    """Sharpest corner (degrees) of the shape in a Selig .dat file, after redrawing it with NOSE_PANELS panels per
    surface (cosine spacing in x, smooth interpolation in sqrt(x)). Returns NaN if the file cannot be read."""
    try:
        xy = np.loadtxt(path, skiprows=1)
        i = int(np.argmin(xy[:, 0]))                       # leading edge = smallest x
        sides = []
        for part in (xy[: i + 1][::-1], xy[i:]):           # both run LE -> TE
            x, y = np.clip(part[:, 0], 0.0, 1.0), part[:, 1]   # cambered NACA files dip a hair below x = 0
            x, k = np.unique(x, return_index=True)
            sides.append(PchipInterpolator(np.sqrt(x), y[k]))
        xs = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, NOSE_PANELS + 1)))
        up, lo = (f(np.sqrt(xs)) for f in sides)
        d = np.diff(np.c_[np.r_[xs[::-1], xs[1:]], np.r_[up[::-1], lo[1:]]], axis=0)
        turn = np.abs(np.degrees(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))))
        return float(turn.max())
    except (OSError, ValueError, IndexError):
        return float("nan")


def load_shapes() -> pd.DataFrame:
    """One table: family, name, thickness, camber for every shape that has a parameter row."""
    new = pd.read_csv(NEW_PARAMS, usecols=["family", "name", "thickness", "camber"])
    naca = pd.read_csv(NACA_PARAMS).rename(columns={"airfoil": "name", "t": "thickness", "m": "camber"})
    naca["family"] = "naca"
    return pd.concat([naca[["family", "name", "thickness", "camber"]], new], ignore_index=True)


def pick_spread(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """n shapes spread evenly (by rank) from the roundest to the sharpest nose."""
    d = df.dropna(subset=["nose_deg"]).sort_values("nose_deg")
    idx = np.unique(np.round(np.linspace(0, len(d) - 1, min(n, len(d)))).astype(int))
    out = d.iloc[idx].copy()
    out["why"] = [f"nose rank {i + 1}/{len(d)}" for i in idx]
    return out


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
    ap.add_argument("--spread", action="store_true", help="pick shapes evenly from round to sharp nose")
    ap.add_argument("--ncrit", type=float, default=DEFAULT_NCRIT)
    a = ap.parse_args()
    if not Path(XFOIL).exists():
        raise SystemExit(f"XFOIL not found at {XFOIL}")

    shapes = load_shapes()
    have = shapes.name.map(lambda n: (GEN / f"{n}.dat").exists())
    if (~have).any():
        print(f"WARNING: {int((~have).sum())} shapes in the parameter files have no .dat in {GEN}, skipped: "
              f"{', '.join(shapes.name[~have].head(5))} ...")
    shapes = shapes[have].copy()
    shapes["nose_deg"] = [nose_deg(GEN / f"{n}.dat") for n in shapes.name]
    TEST_OUT_DIR.mkdir(parents=True, exist_ok=True)
    shapes[["family", "name", "thickness", "camber", "nose_deg"]].round(4).to_csv(NOSE_CSV, index=False)
    print(f"nose_deg per family (all shapes; saved to {NOSE_CSV}):")
    print(shapes.groupby("family").nose_deg.describe()[["count", "min", "50%", "max"]].round(1).to_string())
    if shapes.nose_deg.isna().any():
        print(f"WARNING: nose_deg could not be computed for {int(shapes.nose_deg.isna().sum())} shapes: "
              f"{', '.join(shapes.name[shapes.nose_deg.isna()].head(5))} ...")
    n_files = len(list(GEN.glob("*.dat")))
    print(f"{GEN}: {n_files} .dat files; {len(shapes)} have parameters and can be picked "
          f"({n_files - len(shapes)} without parameters are not testable here)")

    rng = np.random.default_rng(SEED)
    picked = pd.concat([pick_spread(df, a.n) if a.spread else pick(df, a.n, rng)
                        for _, df in shapes.groupby("family", sort=False)])
    jobs = [(GEN / f"{r.name}.dat", re, a.ncrit) for r in picked.itertuples() for re in a.re]
    meta = [(r.family, r.name, r.thickness, r.camber, r.why, re, r.nose_deg)
            for r in picked.itertuples() for re in a.re]
    print(f"\nTesting {len(picked)} shapes ({picked.family.nunique()} families) x {len(a.re)} Re = {len(jobs)} cases, "
          f"{len(ALPHAS)} angles each, {MAX_WORKERS} workers. Re: {[f'{r:g}' for r in a.re]}  Ncrit: {a.ncrit:g}\n")

    records, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for i, ((fam, name, t, c, why, re, nose), (rows, note, timed_out)) in enumerate(
                zip(meta, ex.map(run_case, jobs, chunksize=1)), 1):
            alphas = [r[0] for r in rows]
            records.append(dict(family=fam, name=name, why=why, thickness=round(float(t), 4),
                                camber=round(float(c), 4), nose_deg=round(float(nose), 1), re=re, converged=len(rows), possible=len(ALPHAS),
                                alpha_min=min(alphas) if alphas else np.nan,
                                alpha_max=max(alphas) if alphas else np.nan,
                                timed_out=bool(timed_out), note=note))
            print(f"[{i:>3}/{len(jobs)}] {fam:<9} {name:<16} {why:<13} t={t:.3f} camber={c:+.3f} nose={nose:5.1f} Re={re:<7g} "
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
    print("\nAverage % converged by nose sharpness (all picked shapes, all Re):")
    df["nose_band"] = pd.cut(df.nose_deg, [0, 10, 20, 30, 40, 60, 1000],
                             labels=["<10", "10-20", "20-30", "30-40", "40-60", ">60"])
    print(df.groupby("nose_band", observed=True).agg(cases=("pct", "size"), mean_pct=("pct", "mean")).round(0).to_string())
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