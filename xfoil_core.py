"""Shared XFOIL batch code. Don't run this file; use run_test.py or run_full.py."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

XFOIL = shutil.which("xfoil") or r"C:\xfoil\xfoil.exe"
SOURCES = {  # name -> airfoil folder
    "uiuc": Path("data/airfoils_uiuc"),
    "gen": Path("data/airfoils_gen"),
}
OUT_DIR = Path("data/xfoil_out")
TEST_OUT_DIR = OUT_DIR / "test"

ALPHAS = np.round(np.arange(-5.0, 30.0 + 1e-9, 0.5), 1)  # -5 to 30 deg, 0.5 step (71 angles)
# Sweep plan: start at 0 deg (an easy angle) and go OUTWARD in ONE continuous XFOIL session per direction, so every
# angle starts from the solution of the previous one. (The first version started cold at -5 deg, and a second
# attempt split the sweep into chunks that each restarted XFOIL; both lost cases that converge when swept continuously.)
UP_ALPHAS = ALPHAS[ALPHAS >= 0.0]                              # 0, 0.5 ... 30
DOWN_ALPHAS = np.round(np.arange(0.0, -5.0 - 1e-9, -0.5), 1)   # 0, -0.5 ... -5
RAMP_STEP = 2.5          # warm-up step; only used if a sweep were to start above 0 deg (not the case now)
ITER = 100               # XFOIL iterations per angle
SESSION_TIMEOUT_S = 180  # per XFOIL session (one direction), not per case

# Defaults (override from the command line with --re and --ncrit).
# Chord 0.15 m, nu 1.5e-5 m2/s -> Re = V * 1e4, so 10, 20, 30, 50 m/s.
DEFAULT_RE = (1e5, 2e5, 3e5, 5e5)
DEFAULT_NCRIT = 9.0

NX = 50
XG = 0.5 * (1 - np.cos(np.linspace(0, np.pi, NX)))  # cosine-spaced x/c
MAX_WORKERS = max(1, (os.cpu_count() or 4) - 2)
TEST_CASES = 8
STALL_MARGIN_DEG = 2.0  # stall rule (stated by the user, 07-11): keep angles up to alpha(CLmax) + 2 deg; None = keep all


def cp_name(alpha: float) -> str:
    """Plain numeric file name (alpha -5.0 -> cp_950.txt), safe for XFOIL."""
    return f"cp_{int(round(alpha * 10)) + 1000}.txt"


def build_input(re: float, ncrit: float, chunk: np.ndarray, polar_name: str) -> str:
    start = float(chunk[0])
    ramp = np.arange(0.0, start, RAMP_STEP) if start > 0 else []
    cmds = ["plop", "g", "", "load foil.dat", "", "ppar", "n 160", "", "", "pane",
            "oper", f"visc {re:g}", f"iter {ITER}", "vpar", f"n {ncrit:g}", "",
            "pacc", polar_name, ""]
    for a in ramp:  # warm-up only: no Cp file, rows are filtered out later
        cmds.append(f"alfa {a:g}")
    for a in chunk:
        cmds += [f"alfa {a:g}", f"cpwr {cp_name(a)}"]
    cmds += ["pacc", "", "", "quit"]
    return "\n".join(cmds) + "\n"


def read_polar(path: Path) -> np.ndarray:
    """Rows [alpha, CL, CD, CDp, CM, ...] of converged points; unparsable lines skipped."""
    lines = path.read_text().splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip().startswith("---")), None)
    if start is None:
        return np.empty((0, 0))
    rows = []
    for ln in lines[start + 1:]:
        try:
            vals = [float(v) for v in ln.split()]
        except ValueError:
            continue
        if len(vals) >= 5:
            rows.append(vals[:7])
    return np.array(rows) if rows else np.empty((0, 0))


def read_cp(path: Path) -> np.ndarray:
    """Numeric rows of an XFOIL Cp file as (x, Cp); header lines are skipped."""
    pts = []
    for ln in path.read_text().splitlines():
        try:
            vals = [float(v) for v in ln.split()]
        except ValueError:
            continue
        if len(vals) >= 2:
            pts.append((vals[0], vals[-1]))
    if len(pts) < 10:
        raise ValueError(f"only {len(pts)} numeric rows")
    return np.array(pts)


def to_grid(cp: np.ndarray) -> np.ndarray:
    """Split at the leading edge; interpolate each surface onto XG."""
    x, c = cp[:, 0], cp[:, 1]
    le = int(np.argmin(x))

    def surface(xs, cs):
        order = np.argsort(xs)
        return np.interp(XG, xs[order], cs[order])

    return np.concatenate([surface(x[: le + 1], c[: le + 1]),
                           surface(x[le:], c[le:])])


def run_sweep(tmp: Path, re: float, ncrit: float, alphas: np.ndarray, idx: int):
    """One XFOIL session over one run of angles, in the order given. Returns (rows, why).

    If the session hits the time limit, the angles that converged before it are KEPT, except the last one
    (its Cp file may have been cut off mid-write); why is then "timeout". why is also set if nothing converged."""
    polar_name = f"polar_{idx}.txt"
    timed_out, stdout = False, ""
    try:
        proc = subprocess.run([XFOIL], input=build_input(re, ncrit, alphas, polar_name),
                              cwd=tmp, text=True, capture_output=True,
                              timeout=SESSION_TIMEOUT_S)
        stdout = proc.stdout
    except subprocess.TimeoutExpired:
        timed_out = True
    except OSError as e:
        return [], f"could not start XFOIL ({e})"
    try:
        polar = read_polar(tmp / polar_name)
    except OSError:
        tail = " | ".join(stdout.strip().splitlines()[-3:])
        return [], "timeout" if timed_out else f"no polar file; XFOIL said: {tail}"
    if polar.ndim != 2 or polar.shape[1] < 5:
        return [], "timeout" if timed_out else "no converged angles"
    if timed_out:
        polar = polar[:-1]  # last row may be half-written

    want = {round(float(a), 1) for a in alphas}
    rows = []
    for alpha, cl, cd, _cdp, cm, *_ in polar:
        a = round(float(alpha), 1)
        if a not in want:  # warm-up angle
            continue
        cp_file = tmp / cp_name(a)
        if not cp_file.exists():
            continue
        try:
            cp = to_grid(read_cp(cp_file))
        except (ValueError, IndexError):
            continue
        if np.all(np.isfinite(cp)):
            rows.append((a, cl, cd, cm, cp))
    return rows, "timeout" if timed_out else ("" if rows else "no usable Cp")


def run_case(job):
    """One airfoil at one Re. Returns (rows, note, timed_out)."""
    dat, re, ncrit = job
    rows_all, notes, timed_out = [], [], False
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        shutil.copy(dat, tmp / "foil.dat")
        for idx, (name, alphas) in enumerate((("up", UP_ALPHAS), ("down", DOWN_ALPHAS))):
            rows, why = run_sweep(tmp, re, ncrit, alphas, idx)
            timed_out = timed_out or why == "timeout"
            have = {r[0] for r in rows_all}  # 0 deg is in both sweeps: keep the upward one
            rows_all += [r for r in rows if r[0] not in have]
            if not rows:
                notes.append(f"{name} sweep ({alphas[0]:g} to {alphas[-1]:g} deg): {why}")
    rows_all.sort(key=lambda r: r[0])
    note = "" if rows_all else f"{dat.name} Re={re:g}: " + " | ".join(notes)
    return rows_all, note, timed_out


def stall_cut(rows, margin=STALL_MARGIN_DEG):
    """Drop angles beyond alpha(CLmax) + margin. rows = [(alpha, cl, cd, cm, cp), ...] of ONE airfoil at ONE Re.
    CLmax is the largest CL among the converged angles; if none is past it (stall not reached) nothing is dropped."""
    if margin is None or not rows:
        return rows
    a_max = max(rows, key=lambda r: r[1])[0]
    return [r for r in rows if r[0] <= a_max + margin + 1e-9]


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def show_progress(name, done, total, failed, timeouts, samples, t0, last):
    """One live line, redrawn in place."""
    elapsed = time.time() - t0
    eta = elapsed / done * (total - done) if done else 0
    filled = int(24 * done / total)
    bar = "#" * filled + "-" * (24 - filled)
    line = (f"[{name}] [{bar}] {done}/{total} {100 * done / total:4.1f}% | "
            f"ok {done - failed} fail {failed} t/o {timeouts} | {samples} samples | "
            f"{fmt_time(elapsed)} / ETA {fmt_time(eta)} | {last}")
    cols = shutil.get_terminal_size((120, 20)).columns - 1
    sys.stdout.write("\r" + line[:cols].ljust(cols))
    sys.stdout.flush()


def run_source(name, folder, ex, test_mode, reynolds, ncrit):
    print(f"\n[{name}] Stage 1/3: looking for airfoils in {folder}")
    files = sorted(folder.glob("*.dat"))
    if not files:
        print(f"[{name}] no .dat files found, skipping")
        return
    jobs = [(f, re, ncrit) for f in files for re in reynolds]
    if test_mode:
        jobs = jobs[:: max(1, len(jobs) // TEST_CASES)][:TEST_CASES]
    print(f"[{name}] found {len(files)} airfoils -> {len(jobs)} cases "
          f"(Re {', '.join(f'{r:g}' for r in reynolds)}; Ncrit {ncrit:g}) x {len(ALPHAS)} angles")

    print(f"[{name}] Stage 2/3: running XFOIL on {MAX_WORKERS} workers")
    rec = {k: [] for k in ("airfoil", "re", "ncrit", "alpha", "cl", "cd", "cm", "cp")}
    failed, timeouts, samples, notes, cut_rows = 0, 0, 0, [], 0
    t0 = last_draw = time.time()
    show_progress(name, 0, len(jobs), 0, 0, 0, t0, "starting...")
    for i, (job, (rows, note, timed_out)) in enumerate(
            zip(jobs, ex.map(run_case, jobs, chunksize=1)), 1):
        dat, re, _ = job
        timeouts += timed_out
        kept = stall_cut(rows)
        cut_rows += len(rows) - len(kept)
        rows = kept
        if not rows:
            failed += 1
            if len(notes) < 3:
                notes.append(note)
        samples += len(rows)
        for alpha, cl, cd, cm, cp in rows:
            for k, v in zip(rec, (dat.stem, re, ncrit, alpha, cl, cd, cm, cp)):
                rec[k].append(v)
        if time.time() - last_draw > 0.3 or i == len(jobs):
            show_progress(name, i, len(jobs), failed, timeouts, samples, t0,
                          f"{dat.stem[:20]} Re={re:g}")
            last_draw = time.time()
    print()
    print(f"[{name}] stall rule (CLmax + {STALL_MARGIN_DEG} deg): {cut_rows} rows dropped, {samples} kept")

    print(f"[{name}] Stage 3/3: saving results")
    out_dir = TEST_OUT_DIR if test_mode else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"dataset_{name}.npz"
    csv = out_dir / f"coefficients_{name}.csv"
    np.savez_compressed(npz, xg=XG, **{k: np.asarray(v) for k, v in rec.items()})
    table = pd.DataFrame({k: rec[k] for k in
                          ("airfoil", "re", "ncrit", "alpha", "cl", "cd", "cm")})
    table.to_csv(csv, index=False)

    print(f"[{name}] DONE: {len(table)} samples from {table['airfoil'].nunique()} airfoils, "
          f"{failed} cases with no data, {timeouts} cases hit a timeout, "
          f"{fmt_time(time.time() - t0)}")
    print(f"[{name}] saved: {npz} and {csv}")
    if len(table):
        print(f"[{name}] alpha range converged: {table['alpha'].min():g} to {table['alpha'].max():g}")
        print(table.head(5).to_string(index=False))
    for n in notes:
        print(f"[{name}] example failure: {n}")


def run_all(test_mode, names, reynolds, ncrit):
    if not Path(XFOIL).exists():
        raise SystemExit(f"XFOIL not found at {XFOIL}")
    print(f"XFOIL: {XFOIL} | mode: {'TEST' if test_mode else 'FULL'} | sources: {names} | "
          f"Re: {[f'{r:g}' for r in reynolds]} | Ncrit: {ncrit:g} | workers: {MAX_WORKERS}")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for name in names:
            run_source(name, SOURCES[name], ex, test_mode, reynolds, ncrit)
    print("\nAll done.")


def cli(test_mode: bool):
    """Command line: py run_full.py [uiuc] [gen] [--re 2e5 5e5 ...] [--ncrit 9]"""
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="*", help="uiuc and/or gen (default: both)")
    p.add_argument("--re", nargs="+", type=float, default=list(DEFAULT_RE),
                   help="Reynolds numbers, e.g. --re 2e5 5e5")
    p.add_argument("--ncrit", type=float, default=DEFAULT_NCRIT, help="XFOIL Ncrit")
    a = p.parse_args()
    bad = [s for s in a.sources if s not in SOURCES]
    if bad:
        p.error(f"unknown source(s) {bad}; choose from {list(SOURCES)}")
    run_all(test_mode, a.sources or list(SOURCES), tuple(a.re), a.ncrit)