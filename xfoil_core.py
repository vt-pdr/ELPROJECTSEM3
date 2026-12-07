"""Shared XFOIL batch code. Don't run this file; use run_test.py or run_full.py.

Full run (run_full.py) now
 * writes every 100 finished cases to data/xfoil_out/partial_<source>/ (raw results, before the stall cut), so a
   stopped run is resumed by simply running the same command again (finished cases are skipped);
 * refuses to resume if the airfoil files or the XFOIL settings changed since the partial files were made;
 * appends one line per finished case to data/xfoil_out/run_log_<source>.csv;
 * applies the stall rule (alpha(CLmax) + STALL_MARGIN_DEG) only when it builds the final files;
 * takes the per-session time limit from the environment variable XFOIL_TIMEOUT_S (default 180 s);
 * two-pass use: first a run with a short limit, then `--retry-timeouts` with a longer one, which re-runs ONLY the
   cases that hit the shorter limit and keeps the better result (the one with more converged angles).
Test mode (run_test.py) is unchanged: no partial files, no resume.

Other Ncrit values and subsets (5 Dec 2026) never touch the standard Ncrit 9 files:
 * every output of a source carries a tag: 'gen' / 'uiuc' ONLY for the standard full run at Ncrit 9; any other Ncrit
   adds _ncrit<value>, a run on a list of airfoils adds _<list file name>. Example: --ncrit 4 --airfoils
   data/subset_30pct.txt writes dataset_gen_ncrit4_subset_30pct.npz, coefficients_..., run_log_..., partial_.../;
 * --airfoils FILE: run only the airfoils named in FILE (one name per line, '#' lines ignored); prints how many of the
   list are in each folder and every listed name found in neither folder.
 * --airfoils subset_30pct: the list is BUILT INTO this file (BUILTIN_LISTS below), so no list file is needed; a FILE that
   does not exist but whose name (without folder and .txt) is a built-in list also uses the built-in list, and says so.
   Either way the outputs are named ..._subset_30pct (e.g. dataset_gen_ncrit4_subset_30pct.npz).
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from bisect import bisect_right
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
def _timeout_from_env() -> float:
    raw = os.environ.get("XFOIL_TIMEOUT_S", "180")
    try:
        value = float(raw)
    except ValueError:
        raise SystemExit(f"XFOIL_TIMEOUT_S must be a number of seconds, got {raw!r}")
    if value <= 0:
        raise SystemExit(f"XFOIL_TIMEOUT_S must be above 0, got {raw!r}")
    return value


SESSION_TIMEOUT_S = _timeout_from_env()  # per XFOIL session (one direction), not per case; default 180
CHUNK_CASES = 100        # a full run saves its results to disk every this many finished cases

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


def stall_mask(alpha, cl, margin=STALL_MARGIN_DEG):
    """True for the angles to keep: alpha <= alpha(CLmax) + margin. alpha must be sorted upward; CLmax is the largest
    CL among the converged angles (if none is past it, nothing is dropped)."""
    alpha, cl = np.asarray(alpha, dtype=float), np.asarray(cl, dtype=float)
    if margin is None or len(alpha) == 0:
        return np.ones(len(alpha), dtype=bool)
    return alpha <= alpha[int(np.argmax(cl))] + margin + 1e-9


def stall_cut(rows, margin=STALL_MARGIN_DEG):
    """Same rule on rows [(alpha, cl, cd, cm, cp), ...] of ONE airfoil at ONE Re."""
    if not rows:
        return rows
    keep = stall_mask([r[0] for r in rows], [r[1] for r in rows], margin)
    return [r for r, k in zip(rows, keep) if k]


def run_case_timed(job):
    """run_case plus the seconds it took (used by the full run for the log). run_case itself is unchanged."""
    t0 = time.time()
    rows, note, timed_out = run_case(job)
    return rows, note, timed_out, time.time() - t0


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def show_progress(name, done, total, ends, failed, timeouts, samples, t0, last, skipped=0):
    """One live line, redrawn in place. done/total count cases (airfoil x Re); ends = index of the LAST case of each
    airfoil (an airfoil counts as done when all its cases are); skipped = cases finished in an earlier run."""
    elapsed = time.time() - t0
    ran = done - skipped
    eta = elapsed / ran * (total - done) if ran > 0 else 0
    filled = int(24 * done / total) if total else 24
    bar = "#" * filled + "-" * (24 - filled)
    line = (f"[{name}] [{bar}] {100 * done / max(total, 1):4.1f}% | cases {done}/{total} ({total - done} left) | "
            f"airfoils {bisect_right(ends, done - 1)}/{len(ends)} | {fmt_time(elapsed)} / ETA {fmt_time(eta)} | "
            f"ok {done - failed} fail {failed} t/o {timeouts} | {samples} samples | {last}")
    cols = shutil.get_terminal_size((120, 20)).columns - 1
    sys.stdout.write("\r" + line[:cols].ljust(cols))
    sys.stdout.flush()


def fingerprint(files, reynolds, ncrit) -> str:
    """Identifies everything that decides the numbers: airfoil file contents, Re, Ncrit, angles, XFOIL commands."""
    h = hashlib.sha1()
    for f in files:
        h.update(f.name.encode() + b"\0" + hashlib.sha1(f.read_bytes()).digest())
    h.update(repr((list(map(float, reynolds)), float(ncrit), list(map(float, ALPHAS)), ITER, NX)).encode())
    h.update(build_input(1.0, ncrit, UP_ALPHAS, "polar.txt").encode())
    return h.hexdigest()


CHUNK_KEYS = ("airfoil", "re", "ncrit", "alpha", "cl", "cd", "cm", "cp")
CASE_KEYS = ("case_airfoil", "case_re", "case_n", "case_timeout", "case_limit")


def pending_to_arrays(p: dict) -> dict:
    """Lists collected during the run -> arrays with fixed dtypes (also right when there are no rows at all)."""
    return dict(
        case_airfoil=np.array(p["case_airfoil"], dtype=str),
        case_re=np.array(p["case_re"], dtype=float),
        case_n=np.array(p["case_n"], dtype=np.int64),
        case_timeout=np.array(p["case_timeout"], dtype=bool),
        case_limit=np.array(p["case_limit"], dtype=float),
        airfoil=np.array(p["airfoil"], dtype=str),
        **{k: np.array(p[k], dtype=float) for k in ("re", "ncrit", "alpha", "cl", "cd", "cm")},
        cp=np.array(p["cp"], dtype=float).reshape(-1, 2 * NX))


def save_chunk(pdir: Path, arrays: dict) -> None:
    """Write one chunk file (temp name first, so a crash never leaves a half-written file)."""
    idx = 1 + max((int(p.stem.split("_")[1]) for p in pdir.glob("chunk_??????.npz")), default=0)
    tmp = pdir / f"chunk_{idx:06d}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, pdir / f"chunk_{idx:06d}.npz")


def new_pending() -> dict:
    return {k: [] for k in CHUNK_KEYS + CASE_KEYS}


def load_chunks(pdir: Path) -> list:
    chunks = []
    for p in sorted(pdir.glob("chunk_??????.npz")):
        with np.load(p, allow_pickle=False) as z:
            chunks.append({k: z[k] for k in z.files})
    return chunks


def prepare_partial(pdir: Path, fp: str, name: str) -> list:
    """Create or check data/xfoil_out/partial_<name>. Returns the chunks already saved (empty on a fresh start)."""
    meta = pdir / "meta.json"
    if pdir.exists() and meta.exists():
        if json.loads(meta.read_text()).get("fingerprint") != fp:
            raise SystemExit(
                f"[{name}] The partial results in {pdir} were made with different airfoil files or settings, "
                f"so they cannot be resumed.\nRename or delete that folder yourself (nothing was changed), then run again.")
        return load_chunks(pdir)
    pdir.mkdir(parents=True, exist_ok=True)
    if any(pdir.glob("chunk_*.npz")):
        raise SystemExit(f"[{name}] {pdir} has chunk files but no meta.json; rename or delete the folder, then run again.")
    meta.write_text(json.dumps({"fingerprint": fp, "created": time.strftime("%Y-%m-%d %H:%M:%S")}))
    return []


def best_records(chunks):
    """Look through all saved chunks. Returns (best, tried):
    best[(airfoil, Re)]  = (chunk index, first row, rows, timed_out, limit_s) of the record to use: the latest one,
                           unless it has fewer converged angles than an earlier one;
    tried[(airfoil, Re)] = the longest time limit any record of that case was run with."""
    best, tried = {}, {}
    for ci, c in enumerate(chunks):
        start = 0
        for a, r, n, t, lim in zip(c["case_airfoil"], c["case_re"], c["case_n"], c["case_timeout"], c["case_limit"]):
            n, key = int(n), (str(a), float(r))
            if key not in best or n >= best[key][2]:
                best[key] = (ci, start, n, bool(t), float(lim))
            tried[key] = max(tried.get(key, 0.0), float(lim))
            start += n
    return best, tried


def output_tag(name, ncrit, subset_file=None):
    """Name used for every output of a source. Only the standard full run at Ncrit 9 is called plainly 'gen' / 'uiuc';
    any other Ncrit or a run on a list of airfoils gets its own name, so it can never overwrite the Ncrit 9 files."""
    tag = name
    if float(ncrit) != DEFAULT_NCRIT:
        tag += f"_ncrit{float(ncrit):g}"
    if subset_file:
        tag += f"_{Path(subset_file).stem}"
    return tag


# Airfoil lists built into this file (5 Dec 2026), used by --airfoils <name>.
# subset_30pct: the shapes of the Ncrit 4 XFOIL run, made from data/ml_splits.csv (column split_logical): 30 % of the
# TRAINING shapes of every family (train + uiuc_train; only shapes that have Ncrit 9 data), chosen by sorting each family
# on the MD5 of the airfoil name (fixed, repeatable), plus ALL validation shapes (val + val_uiuc); no test shapes.
# 2158 names: cst 109, ellipse 77, g2aero 410, joukowski 89, naca 475, plate 60, uiuc 342 training + 596 validation.
BUILTIN_LISTS = {"subset_30pct": """
cst_0427 cst_0162 cst_0411 cst_0407 cst_0205 cst_0372 cst_0114 cst_0288 cst_0199 cst_0239 cst_0334 cst_0404 cst_0051
cst_0464 cst_0243 cst_0028 cst_0244 cst_0182 cst_0123 cst_0265 cst_0220 cst_0122 cst_0343 cst_0495 cst_0368 cst_0476
cst_0365 cst_0270 cst_0029 cst_0017 cst_0269 cst_0456 cst_0489 cst_0108 cst_0272 cst_0413 cst_0167 cst_0195 cst_0316
cst_0459 cst_0394 cst_0200 cst_0278 cst_0439 cst_0088 cst_0483 cst_0326 cst_0359 cst_0329 cst_0296 cst_0275 cst_0444
cst_0436 cst_0351 cst_0133 cst_0477 cst_0012 cst_0466 cst_0416 cst_0442 cst_0177 cst_0202 cst_0188 cst_0420 cst_0348
cst_0367 cst_0268 cst_0038 cst_0350 cst_0485 cst_0294 cst_0330 cst_0011 cst_0312 cst_0393 cst_0015 cst_0271 cst_0130
cst_0060 cst_0241 cst_0360 cst_0040 cst_0055 cst_0223 cst_0210 cst_0347 cst_0499 cst_0235 cst_0113 cst_0194 cst_0019
cst_0137 cst_0080 cst_0081 cst_0175 cst_0046 cst_0212 cst_0039 cst_0287 cst_0099 cst_0240 cst_0074 cst_0336 cst_0441
cst_0097 cst_0290 cst_0349 cst_0256 cst_0479 ellipse_0166 ellipse_0012 ellipse_0253 ellipse_0220 ellipse_0080
ellipse_0244 ellipse_0033 ellipse_0013 ellipse_0183 ellipse_0024 ellipse_0061 ellipse_0214 ellipse_0132 ellipse_0043
ellipse_0083 ellipse_0046 ellipse_0028 ellipse_0056 ellipse_0090 ellipse_0160 ellipse_0079 ellipse_0225 ellipse_0237
ellipse_0195 ellipse_0248 ellipse_0034 ellipse_0131 ellipse_0185 ellipse_0062 ellipse_0077 ellipse_0059 ellipse_0186
ellipse_0117 ellipse_0146 ellipse_0218 ellipse_0208 ellipse_0127 ellipse_0053 ellipse_0029 ellipse_0193 ellipse_0134
ellipse_0162 ellipse_0235 ellipse_0014 ellipse_0008 ellipse_0094 ellipse_0229 ellipse_0140 ellipse_0115 ellipse_0066
ellipse_0191 ellipse_0007 ellipse_0084 ellipse_0000 ellipse_0101 ellipse_0069 ellipse_0096 ellipse_0060 ellipse_0057
ellipse_0120 ellipse_0110 ellipse_0228 ellipse_0068 ellipse_0052 ellipse_0177 ellipse_0147 ellipse_0176 ellipse_0232
ellipse_0070 ellipse_0158 ellipse_0170 ellipse_0187 ellipse_0074 ellipse_0247 ellipse_0144 ellipse_0019 ellipse_0210
g2aero_0110 g2aero_1396 g2aero_1585 g2aero_1186 g2aero_1767 g2aero_0992 g2aero_1921 g2aero_0108 g2aero_1953
g2aero_0961 g2aero_1093 g2aero_1526 g2aero_1648 g2aero_1541 g2aero_1907 g2aero_1754 g2aero_1114 g2aero_1420
g2aero_1879 g2aero_0990 g2aero_0462 g2aero_1972 g2aero_1174 g2aero_0701 g2aero_1213 g2aero_0421 g2aero_0804
g2aero_0048 g2aero_1967 g2aero_0393 g2aero_0012 g2aero_1430 g2aero_1267 g2aero_0486 g2aero_0609 g2aero_0812
g2aero_0934 g2aero_0562 g2aero_0028 g2aero_1999 g2aero_0639 g2aero_1403 g2aero_0349 g2aero_1935 g2aero_0985
g2aero_1731 g2aero_1750 g2aero_1362 g2aero_0375 g2aero_1932 g2aero_1346 g2aero_0078 g2aero_1888 g2aero_1364
g2aero_1918 g2aero_1833 g2aero_1558 g2aero_0903 g2aero_0245 g2aero_0672 g2aero_1507 g2aero_0840 g2aero_1436
g2aero_1319 g2aero_1449 g2aero_0596 g2aero_0075 g2aero_0492 g2aero_0120 g2aero_1482 g2aero_1973 g2aero_0086
g2aero_0458 g2aero_0276 g2aero_1685 g2aero_0256 g2aero_1159 g2aero_1185 g2aero_0930 g2aero_0428 g2aero_0203
g2aero_0266 g2aero_0363 g2aero_1672 g2aero_0603 g2aero_0060 g2aero_0209 g2aero_1895 g2aero_1713 g2aero_0784
g2aero_1144 g2aero_0578 g2aero_0874 g2aero_1519 g2aero_0444 g2aero_0971 g2aero_0541 g2aero_0660 g2aero_0528
g2aero_0484 g2aero_1483 g2aero_1098 g2aero_0744 g2aero_1601 g2aero_0194 g2aero_1022 g2aero_0386 g2aero_0873
g2aero_1959 g2aero_1684 g2aero_1410 g2aero_0151 g2aero_1002 g2aero_0399 g2aero_1642 g2aero_1058 g2aero_1560
g2aero_0031 g2aero_1508 g2aero_0014 g2aero_0204 g2aero_0009 g2aero_0937 g2aero_0442 g2aero_0510 g2aero_0620
g2aero_0959 g2aero_1274 g2aero_1197 g2aero_1561 g2aero_1200 g2aero_1840 g2aero_1665 g2aero_0366 g2aero_1291
g2aero_1129 g2aero_0712 g2aero_1283 g2aero_1447 g2aero_1844 g2aero_0822 g2aero_0953 g2aero_0770 g2aero_1666
g2aero_0582 g2aero_1608 g2aero_1884 g2aero_0242 g2aero_1559 g2aero_1705 g2aero_0828 g2aero_1635 g2aero_1001
g2aero_1427 g2aero_0945 g2aero_1873 g2aero_0782 g2aero_0321 g2aero_1518 g2aero_1696 g2aero_0935 g2aero_0472
g2aero_0197 g2aero_0595 g2aero_1659 g2aero_1351 g2aero_0162 g2aero_1825 g2aero_0068 g2aero_1760 g2aero_1988
g2aero_0427 g2aero_0687 g2aero_0272 g2aero_0037 g2aero_0894 g2aero_1008 g2aero_0139 g2aero_0574 g2aero_0942
g2aero_0193 g2aero_1881 g2aero_1718 g2aero_0474 g2aero_0062 g2aero_0015 g2aero_1596 g2aero_1681 g2aero_0368
g2aero_1815 g2aero_1172 g2aero_0895 g2aero_0097 g2aero_0353 g2aero_1607 g2aero_1266 g2aero_0602 g2aero_0816
g2aero_1021 g2aero_1520 g2aero_0965 g2aero_1675 g2aero_0814 g2aero_0189 g2aero_1068 g2aero_1934 g2aero_1678
g2aero_1082 g2aero_0964 g2aero_1914 g2aero_0771 g2aero_1503 g2aero_1721 g2aero_1026 g2aero_1030 g2aero_0614
g2aero_0906 g2aero_1536 g2aero_1984 g2aero_1426 g2aero_0483 g2aero_1500 g2aero_1890 g2aero_0412 g2aero_0212
g2aero_0668 g2aero_0065 g2aero_0607 g2aero_0155 g2aero_1917 g2aero_1363 g2aero_1980 g2aero_0724 g2aero_0008
g2aero_0837 g2aero_1421 g2aero_1609 g2aero_1416 g2aero_1473 g2aero_1169 g2aero_1221 g2aero_1329 g2aero_1078
g2aero_1831 g2aero_0788 g2aero_1445 g2aero_0325 g2aero_1554 g2aero_0641 g2aero_0671 g2aero_0073 g2aero_1025
g2aero_1043 g2aero_0034 g2aero_0793 g2aero_1339 g2aero_0174 g2aero_0809 g2aero_1624 g2aero_1135 g2aero_1865
g2aero_1326 g2aero_1687 g2aero_0314 g2aero_1457 g2aero_0220 g2aero_1217 g2aero_1570 g2aero_1580 g2aero_1306
g2aero_1549 g2aero_0717 g2aero_0955 g2aero_1161 g2aero_0157 g2aero_0032 g2aero_0969 g2aero_0968 g2aero_0958
g2aero_0153 g2aero_0408 g2aero_0329 g2aero_1289 g2aero_1432 g2aero_1381 g2aero_0797 g2aero_1818 g2aero_1902
g2aero_1711 g2aero_0743 g2aero_0807 g2aero_1652 g2aero_0191 g2aero_0274 g2aero_1307 g2aero_0420 g2aero_0171
g2aero_0929 g2aero_1909 g2aero_1490 g2aero_0488 g2aero_1105 g2aero_0529 g2aero_1621 g2aero_1035 g2aero_0185
g2aero_0604 g2aero_1156 g2aero_0893 g2aero_1736 g2aero_0390 g2aero_0864 g2aero_0767 g2aero_0238 g2aero_0172
g2aero_0749 g2aero_0925 g2aero_0787 g2aero_0214 g2aero_1273 g2aero_0129 g2aero_1350 g2aero_1347 g2aero_0590
g2aero_0373 g2aero_1460 g2aero_0647 g2aero_0880 g2aero_0333 g2aero_1027 g2aero_0296 g2aero_0449 g2aero_0888
g2aero_0686 g2aero_1880 g2aero_1951 g2aero_1168 g2aero_1807 g2aero_1315 g2aero_0388 g2aero_1383 g2aero_1821
g2aero_0847 g2aero_0385 g2aero_0297 g2aero_1661 g2aero_0439 g2aero_1688 g2aero_1443 g2aero_0316 g2aero_0630
g2aero_1495 g2aero_1220 g2aero_1308 g2aero_0576 g2aero_1960 g2aero_0163 g2aero_0277 g2aero_0436 g2aero_0405
g2aero_0253 g2aero_0347 g2aero_1042 g2aero_1014 g2aero_0089 g2aero_0124 g2aero_1160 g2aero_0598 g2aero_0265
g2aero_0981 g2aero_1415 g2aero_1982 g2aero_1683 g2aero_1248 g2aero_0757 g2aero_0709 g2aero_1203 g2aero_0317
g2aero_1063 g2aero_1875 g2aero_1525 g2aero_0698 g2aero_1945 g2aero_0612 g2aero_0326 g2aero_0559 g2aero_0670
g2aero_1990 g2aero_1854 g2aero_0883 g2aero_0691 g2aero_0322 g2aero_1477 g2aero_0339 g2aero_1599 g2aero_0137
g2aero_1610 g2aero_0555 g2aero_1963 g2aero_0707 g2aero_1412 g2aero_0956 g2aero_1505 g2aero_1478 g2aero_0190
g2aero_0952 g2aero_0538 g2aero_0404 g2aero_1349 g2aero_1018 joukowski_0431 joukowski_0412 joukowski_0202
joukowski_0180 joukowski_0449 joukowski_0074 joukowski_0490 joukowski_0219 joukowski_0251 joukowski_0010
joukowski_0470 joukowski_0368 joukowski_0342 joukowski_0359 joukowski_0178 joukowski_0050 joukowski_0257
joukowski_0462 joukowski_0238 joukowski_0444 joukowski_0372 joukowski_0375 joukowski_0266 joukowski_0271
joukowski_0165 joukowski_0355 joukowski_0084 joukowski_0456 joukowski_0373 joukowski_0041 joukowski_0171
joukowski_0051 joukowski_0393 joukowski_0097 joukowski_0073 joukowski_0335 joukowski_0280 joukowski_0491
joukowski_0473 joukowski_0400 joukowski_0199 joukowski_0065 joukowski_0264 joukowski_0070 joukowski_0048
joukowski_0432 joukowski_0320 joukowski_0188 joukowski_0131 joukowski_0229 joukowski_0250 joukowski_0120
joukowski_0005 joukowski_0272 joukowski_0057 joukowski_0135 joukowski_0015 joukowski_0086 joukowski_0374
joukowski_0204 joukowski_0183 joukowski_0346 joukowski_0300 joukowski_0497 joukowski_0345 joukowski_0071
joukowski_0031 joukowski_0338 joukowski_0418 joukowski_0095 joukowski_0349 joukowski_0207 joukowski_0333
joukowski_0440 joukowski_0471 joukowski_0348 joukowski_0102 joukowski_0465 joukowski_0066 joukowski_0149
joukowski_0008 joukowski_0389 joukowski_0256 joukowski_0012 joukowski_0002 joukowski_0290 joukowski_0302
joukowski_0309 joukowski_0299 gen_naca_1897 gen_naca_0720 gen_naca_1574 gen_naca_0306 gen_naca_0811 gen_naca_0004
gen_naca_0089 gen_naca_0075 gen_naca_1904 gen_naca_1849 gen_naca_1366 gen_naca_0006 gen_naca_0198 gen_naca_0579
gen_naca_0586 gen_naca_0605 gen_naca_1020 gen_naca_0653 gen_naca_1797 gen_naca_0252 gen_naca_0288 gen_naca_1161
gen_naca_1591 gen_naca_0248 gen_naca_0727 gen_naca_1097 gen_naca_1152 gen_naca_1826 gen_naca_0455 gen_naca_0173
gen_naca_0786 gen_naca_1511 gen_naca_1043 gen_naca_1380 gen_naca_0394 gen_naca_1899 gen_naca_1151 gen_naca_0070
gen_naca_0364 gen_naca_1470 gen_naca_0872 gen_naca_0625 gen_naca_1084 gen_naca_1864 gen_naca_1957 gen_naca_0924
gen_naca_1939 gen_naca_1988 gen_naca_1393 gen_naca_1310 gen_naca_1478 gen_naca_0415 gen_naca_1038 gen_naca_0051
gen_naca_1505 gen_naca_1211 gen_naca_1537 gen_naca_1907 gen_naca_0602 gen_naca_1541 gen_naca_0560 gen_naca_0674
gen_naca_0128 gen_naca_0176 gen_naca_1396 gen_naca_0126 gen_naca_0793 gen_naca_1109 gen_naca_1998 gen_naca_0286
gen_naca_0542 gen_naca_0745 gen_naca_0433 gen_naca_1925 gen_naca_0512 gen_naca_1476 gen_naca_1281 gen_naca_1361
gen_naca_1357 gen_naca_1100 gen_naca_0274 gen_naca_0704 gen_naca_0692 gen_naca_1539 gen_naca_0963 gen_naca_0227
gen_naca_0168 gen_naca_1717 gen_naca_1860 gen_naca_1990 gen_naca_0159 gen_naca_0495 gen_naca_1356 gen_naca_1959
gen_naca_0556 gen_naca_0330 gen_naca_0599 gen_naca_0667 gen_naca_0897 gen_naca_0177 gen_naca_1642 gen_naca_0172
gen_naca_1283 gen_naca_0816 gen_naca_1756 gen_naca_1742 gen_naca_1390 gen_naca_0317 gen_naca_0479 gen_naca_0002
gen_naca_0295 gen_naca_0968 gen_naca_0245 gen_naca_1888 gen_naca_1411 gen_naca_1890 gen_naca_1556 gen_naca_0123
gen_naca_0979 gen_naca_0483 gen_naca_0354 gen_naca_1609 gen_naca_0839 gen_naca_0684 gen_naca_0244 gen_naca_0510
gen_naca_1290 gen_naca_0212 gen_naca_1240 gen_naca_1892 gen_naca_1201 gen_naca_1665 gen_naca_0389 gen_naca_0567
gen_naca_1044 gen_naca_1910 gen_naca_1824 gen_naca_1841 gen_naca_0791 gen_naca_0184 gen_naca_0235 gen_naca_1231
gen_naca_0277 gen_naca_0181 gen_naca_0588 gen_naca_0977 gen_naca_1463 gen_naca_0873 gen_naca_1576 gen_naca_1371
gen_naca_1154 gen_naca_0558 gen_naca_1187 gen_naca_1183 gen_naca_1027 gen_naca_1017 gen_naca_0498 gen_naca_0790
gen_naca_0318 gen_naca_1182 gen_naca_0854 gen_naca_0367 gen_naca_1453 gen_naca_1165 gen_naca_1533 gen_naca_1415
gen_naca_0225 gen_naca_1763 gen_naca_1214 gen_naca_0179 gen_naca_0376 gen_naca_1484 gen_naca_0262 gen_naca_1373
gen_naca_0846 gen_naca_1358 gen_naca_0954 gen_naca_0697 gen_naca_1118 gen_naca_1272 gen_naca_1034 gen_naca_0679
gen_naca_0643 gen_naca_0837 gen_naca_0959 gen_naca_1931 gen_naca_1296 gen_naca_0234 gen_naca_1218 gen_naca_0737
gen_naca_0632 gen_naca_0435 gen_naca_1581 gen_naca_1832 gen_naca_0796 gen_naca_0777 gen_naca_1672 gen_naca_0353
gen_naca_0886 gen_naca_0271 gen_naca_1394 gen_naca_0735 gen_naca_1403 gen_naca_1173 gen_naca_1007 gen_naca_1234
gen_naca_1935 gen_naca_0265 gen_naca_0170 gen_naca_0013 gen_naca_1195 gen_naca_1278 gen_naca_1123 gen_naca_1697
gen_naca_0845 gen_naca_0970 gen_naca_1699 gen_naca_1754 gen_naca_1262 gen_naca_1459 gen_naca_0100 gen_naca_0413
gen_naca_0553 gen_naca_1342 gen_naca_1681 gen_naca_0163 gen_naca_1781 gen_naca_1504 gen_naca_0356 gen_naca_0055
gen_naca_0008 gen_naca_1791 gen_naca_1498 gen_naca_1362 gen_naca_1248 gen_naca_1060 gen_naca_1322 gen_naca_1785
gen_naca_0649 gen_naca_1555 gen_naca_1767 gen_naca_0033 gen_naca_0284 gen_naca_0430 gen_naca_0850 gen_naca_0909
gen_naca_0655 gen_naca_1999 gen_naca_1146 gen_naca_0825 gen_naca_1793 gen_naca_0802 gen_naca_1143 gen_naca_1538
gen_naca_0221 gen_naca_1422 gen_naca_0520 gen_naca_1593 gen_naca_1773 gen_naca_1968 gen_naca_1210 gen_naca_1710
gen_naca_1299 gen_naca_0137 gen_naca_1086 gen_naca_1229 gen_naca_1527 gen_naca_0575 gen_naca_0146 gen_naca_0400
gen_naca_0688 gen_naca_1858 gen_naca_0832 gen_naca_1382 gen_naca_1455 gen_naca_1979 gen_naca_0016 gen_naca_0272
gen_naca_0932 gen_naca_1803 gen_naca_1217 gen_naca_0125 gen_naca_1421 gen_naca_1863 gen_naca_0691 gen_naca_1558
gen_naca_1129 gen_naca_0371 gen_naca_0591 gen_naca_1365 gen_naca_0847 gen_naca_1395 gen_naca_1194 gen_naca_1644
gen_naca_1334 gen_naca_0773 gen_naca_0373 gen_naca_0772 gen_naca_0436 gen_naca_0414 gen_naca_1658 gen_naca_1114
gen_naca_1607 gen_naca_0955 gen_naca_1052 gen_naca_1620 gen_naca_1150 gen_naca_1917 gen_naca_0363 gen_naca_0369
gen_naca_1580 gen_naca_0540 gen_naca_1057 gen_naca_1090 gen_naca_0784 gen_naca_1185 gen_naca_1271 gen_naca_1350
gen_naca_0964 gen_naca_1156 gen_naca_1845 gen_naca_0161 gen_naca_0693 gen_naca_1663 gen_naca_1645 gen_naca_1460
gen_naca_0617 gen_naca_1036 gen_naca_0614 gen_naca_1289 gen_naca_0419 gen_naca_1772 gen_naca_0554 gen_naca_0957
gen_naca_1101 gen_naca_1440 gen_naca_0226 gen_naca_1047 gen_naca_1592 gen_naca_1528 gen_naca_1934 gen_naca_0279
gen_naca_0515 gen_naca_0651 gen_naca_0292 gen_naca_0640 gen_naca_1725 gen_naca_0053 gen_naca_0232 gen_naca_1765
gen_naca_1293 gen_naca_1730 gen_naca_1127 gen_naca_0092 gen_naca_1255 gen_naca_1513 gen_naca_0488 gen_naca_1937
gen_naca_0676 gen_naca_0357 gen_naca_1435 gen_naca_1305 gen_naca_0054 gen_naca_0270 gen_naca_1331 gen_naca_0809
gen_naca_0509 gen_naca_1482 gen_naca_1843 gen_naca_1068 gen_naca_1388 gen_naca_0669 gen_naca_1760 gen_naca_0989
gen_naca_1008 gen_naca_1300 gen_naca_0107 gen_naca_0447 gen_naca_1972 gen_naca_1669 gen_naca_0335 gen_naca_0461
gen_naca_1001 gen_naca_1222 gen_naca_0569 gen_naca_1844 gen_naca_0180 gen_naca_0097 gen_naca_1657 gen_naca_0798
gen_naca_1901 gen_naca_0516 gen_naca_1117 gen_naca_1348 gen_naca_0536 gen_naca_1369 gen_naca_1003 gen_naca_0733
gen_naca_1525 gen_naca_0104 gen_naca_1557 gen_naca_0160 gen_naca_0754 gen_naca_0195 gen_naca_0563 gen_naca_0478
gen_naca_1978 gen_naca_0010 gen_naca_0940 gen_naca_0910 gen_naca_0758 gen_naca_1944 gen_naca_1579 gen_naca_0167
gen_naca_0228 gen_naca_1879 gen_naca_0746 gen_naca_1789 gen_naca_1311 gen_naca_1028 gen_naca_1872 gen_naca_1126
gen_naca_0124 gen_naca_0469 gen_naca_0642 gen_naca_1559 gen_naca_1013 gen_naca_1909 gen_naca_0222 gen_naca_0399
gen_naca_0316 gen_naca_1745 gen_naca_0481 gen_naca_0677 gen_naca_0841 gen_naca_0916 gen_naca_0502 gen_naca_0665
gen_naca_1226 gen_naca_1656 gen_naca_0852 gen_naca_0421 gen_naca_1401 gen_naca_1679 gen_naca_0395 gen_naca_1969
gen_naca_0827 gen_naca_0690 gen_naca_1884 gen_naca_1523 gen_naca_1203 gen_naca_0672 gen_naca_0709 gen_naca_0326
gen_naca_1489 gen_naca_0079 gen_naca_0713 gen_naca_1705 gen_naca_0779 gen_naca_0361 gen_naca_0621 gen_naca_0043
gen_naca_1071 gen_naca_0366 gen_naca_1757 gen_naca_0014 gen_naca_1252 gen_naca_0474 gen_naca_1563 gen_naca_1024
gen_naca_1423 gen_naca_0203 gen_naca_1771 gen_naca_0068 gen_naca_0294 plate_0061 plate_0050 plate_0001 plate_0030
plate_0210 plate_0032 plate_0174 plate_0128 plate_0278 plate_0275 plate_0191 plate_0173 plate_0093 plate_0099
plate_0204 plate_0009 plate_0279 plate_0298 plate_0227 plate_0164 plate_0160 plate_0185 plate_0209 plate_0119
plate_0262 plate_0186 plate_0241 plate_0120 plate_0002 plate_0252 plate_0033 plate_0108 plate_0063 plate_0165
plate_0226 plate_0073 plate_0023 plate_0097 plate_0000 plate_0152 plate_0235 plate_0225 plate_0220 plate_0237
plate_0161 plate_0090 plate_0274 plate_0216 plate_0111 plate_0205 plate_0078 plate_0136 plate_0003 plate_0206
plate_0026 plate_0102 plate_0007 plate_0283 plate_0025 plate_0142 e478 e420 isa571 naca0006 mh106 hq158 goe411 e593
e1212mod oaf128 hq3513 clarkv rc10b3 s4061 oaf102 sa7036 hs1430 m7 e329 e328 usa35a usa35 mh32 n642415 m18 ah93156
fx74130wp1 goe190 n9 cal1215j goe798 goe559 raf31 goe780 mh121 goe365 fx71l150 sg6043 ah7476 c5d zv15_35 goe797
rhodesg34 goe09k n64108 goe437 vr12 eh2012 e874 ames03 sc20404 fx83w227 ag26 goe328 e344 vr7 goe124 ht33 e637 goe679
goe646 ag14 fg3 mi-strut1 naca651412 usa22 goe796 mh20 goe385 as6094 mh62 raf6prop_sm goe346 c5b goe281 e562 sd7032
e392 n64012 isa960 goe483 vr13 goe155 goe444 e421 bacxxx n64212 goe07k goe758 goe233 hq359 vr14 goe488 naca001264
goe500 naca64209 e561 ds21 sc1012r8 c5c esa40 hq3012 mh26 b707e goe566 geminism df101 goe121 s3024 e435 goe398
ua2-180 ea61012 naca2411 goe522 bacj ah79100a e374 n2h15 n63412 s9032 mh61 mb253515sm davis naca633418 vr1 isa962
hq300gd2 goe503 e502 fx66182 mi-vawt1 sokolov goe462 ist-mt1-12 fx73170a hq07 e376 ah83159 goe184 c5a s2050 w1011
naca671215 goe278 hq3512 jx-gs-06 goe650 rc0864c e180 e546 goe564 fx79w151a goe228 hs1712 e485 e49 fx67k170 goe101
goe225 e228 goe655 m25 mh81 goe528 naca16018 rhodesg30 s8021 boe103 goe303 rae5215 naca663418 s8055 n6h15 goe481a
fx08s176 goe417a rc10n1 sc20706 lg10sc ht14 v43015 n63215b goe507 naca662215 n63212 n63010a nacam6 goe10k m14 s7012
naca65206 goe386 goe417 goe682 goe599 rc08b3 goe738 psu-90-125wl wb140 prandtl-d-centerline r1082t goe509 sa7038
s3021 e1213 s7075 goe323 fx05188 tempest3 n2414 goe479 goe746 dae51 dai1335 s1221-4deg-flap goe502 mh38 e61 giiin
goe602 s9037 goe226 hq208 ebambino7 e407 ht13 ag10 e858 rae102 goe134 goe434 e850 kc135d sd8000 ah93w257 ah21-7
naca001034 gs1 ag53 e552 naca634221 goe298 rae2822 goe448 m6 s1221 goe523 naca63209 goe167 raf19 fx75193 s7055
k3311sm v13009 e360 hor12 mh122 naca64a410 goe506 e1230 goe336 mh104 naca66210 goe331 ag24 goe165 hq258 rhodesg36
goe529 goe496 ua79sf18 goe571 e591 s4083 du-80-176-v1 goe122 gw27 fx61184 e417 fx67k150 m15 stcyr171 fx66196v
fx77w121 rae69ck rg12 usa51 l188root e521 hq159b goe195 naca2410 goe610b e197 s6061 sc1094r8 goe405 ls417 goe600
goe373 mrc15 goe518 goe711 e226 sp4721bs ag38 ch10sm hq159 n22 e864 sd6060 e540 naca652415 sc20402 ag18 ua79sfm
goe116 naca23021 e1211 hq108 s8064 mh45 goe439 mh92 usa28 ah93k131 goe508 goe494 r1145msf goe393 sa7024 naca652215
fx63100 fg4 nn7mk20 sm701 e838 goe391 s8066 goe526 e399 cst_0004 cst_0013 cst_0049 cst_0056 cst_0072 cst_0086
cst_0087 cst_0091 cst_0098 cst_0105 cst_0107 cst_0111 cst_0115 cst_0149 cst_0157 cst_0169 cst_0174 cst_0180 cst_0184
cst_0197 cst_0209 cst_0214 cst_0218 cst_0219 cst_0237 cst_0248 cst_0259 cst_0264 cst_0281 cst_0300 cst_0303 cst_0346
cst_0361 cst_0370 cst_0381 cst_0395 cst_0403 cst_0425 cst_0433 cst_0435 cst_0438 cst_0460 cst_0462 cst_0470 cst_0493
g2aero_0006 g2aero_0038 g2aero_0059 g2aero_0070 g2aero_0095 g2aero_0100 g2aero_0122 g2aero_0126 g2aero_0127
g2aero_0134 g2aero_0180 g2aero_0181 g2aero_0182 g2aero_0222 g2aero_0226 g2aero_0231 g2aero_0247 g2aero_0260
g2aero_0261 g2aero_0268 g2aero_0278 g2aero_0279 g2aero_0289 g2aero_0318 g2aero_0320 g2aero_0354 g2aero_0362
g2aero_0383 g2aero_0384 g2aero_0387 g2aero_0392 g2aero_0401 g2aero_0402 g2aero_0406 g2aero_0411 g2aero_0424
g2aero_0426 g2aero_0470 g2aero_0487 g2aero_0494 g2aero_0503 g2aero_0504 g2aero_0506 g2aero_0509 g2aero_0515
g2aero_0516 g2aero_0544 g2aero_0568 g2aero_0569 g2aero_0571 g2aero_0575 g2aero_0605 g2aero_0613 g2aero_0627
g2aero_0631 g2aero_0635 g2aero_0644 g2aero_0654 g2aero_0663 g2aero_0694 g2aero_0723 g2aero_0726 g2aero_0746
g2aero_0759 g2aero_0760 g2aero_0769 g2aero_0773 g2aero_0774 g2aero_0776 g2aero_0777 g2aero_0790 g2aero_0798
g2aero_0800 g2aero_0801 g2aero_0808 g2aero_0820 g2aero_0832 g2aero_0839 g2aero_0849 g2aero_0852 g2aero_0853
g2aero_0866 g2aero_0886 g2aero_0887 g2aero_0889 g2aero_0898 g2aero_0912 g2aero_0913 g2aero_0931 g2aero_0946
g2aero_0957 g2aero_0978 g2aero_0979 g2aero_1004 g2aero_1012 g2aero_1034 g2aero_1052 g2aero_1070 g2aero_1077
g2aero_1083 g2aero_1087 g2aero_1127 g2aero_1148 g2aero_1176 g2aero_1177 g2aero_1243 g2aero_1249 g2aero_1251
g2aero_1253 g2aero_1270 g2aero_1293 g2aero_1299 g2aero_1309 g2aero_1328 g2aero_1330 g2aero_1342 g2aero_1361
g2aero_1388 g2aero_1395 g2aero_1401 g2aero_1407 g2aero_1417 g2aero_1418 g2aero_1431 g2aero_1452 g2aero_1465
g2aero_1501 g2aero_1510 g2aero_1511 g2aero_1513 g2aero_1551 g2aero_1563 g2aero_1574 g2aero_1590 g2aero_1602
g2aero_1617 g2aero_1619 g2aero_1622 g2aero_1632 g2aero_1640 g2aero_1646 g2aero_1658 g2aero_1676 g2aero_1706
g2aero_1708 g2aero_1739 g2aero_1771 g2aero_1782 g2aero_1787 g2aero_1790 g2aero_1792 g2aero_1798 g2aero_1805
g2aero_1860 g2aero_1870 g2aero_1891 g2aero_1911 g2aero_1920 g2aero_1922 g2aero_1923 g2aero_1937 g2aero_1942
g2aero_1944 g2aero_1961 g2aero_1964 g2aero_1965 g2aero_1971 g2aero_1975 g2aero_1979 g2aero_1989 g2aero_1992
gen_naca_0000 gen_naca_0003 gen_naca_0015 gen_naca_0027 gen_naca_0042 gen_naca_0059 gen_naca_0061 gen_naca_0065
gen_naca_0074 gen_naca_0080 gen_naca_0102 gen_naca_0105 gen_naca_0109 gen_naca_0117 gen_naca_0119 gen_naca_0120
gen_naca_0132 gen_naca_0139 gen_naca_0164 gen_naca_0165 gen_naca_0171 gen_naca_0192 gen_naca_0206 gen_naca_0211
gen_naca_0215 gen_naca_0224 gen_naca_0264 gen_naca_0302 gen_naca_0325 gen_naca_0332 gen_naca_0334 gen_naca_0338
gen_naca_0347 gen_naca_0351 gen_naca_0368 gen_naca_0388 gen_naca_0403 gen_naca_0426 gen_naca_0437 gen_naca_0438
gen_naca_0466 gen_naca_0467 gen_naca_0489 gen_naca_0501 gen_naca_0503 gen_naca_0508 gen_naca_0523 gen_naca_0545
gen_naca_0549 gen_naca_0555 gen_naca_0557 gen_naca_0559 gen_naca_0566 gen_naca_0583 gen_naca_0592 gen_naca_0594
gen_naca_0597 gen_naca_0598 gen_naca_0600 gen_naca_0603 gen_naca_0607 gen_naca_0608 gen_naca_0615 gen_naca_0634
gen_naca_0670 gen_naca_0681 gen_naca_0687 gen_naca_0695 gen_naca_0717 gen_naca_0721 gen_naca_0724 gen_naca_0730
gen_naca_0759 gen_naca_0761 gen_naca_0778 gen_naca_0783 gen_naca_0799 gen_naca_0805 gen_naca_0820 gen_naca_0830
gen_naca_0835 gen_naca_0838 gen_naca_0840 gen_naca_0857 gen_naca_0864 gen_naca_0867 gen_naca_0869 gen_naca_0871
gen_naca_0896 gen_naca_0918 gen_naca_0950 gen_naca_0956 gen_naca_0976 gen_naca_0987 gen_naca_1006 gen_naca_1029
gen_naca_1051 gen_naca_1053 gen_naca_1064 gen_naca_1074 gen_naca_1080 gen_naca_1107 gen_naca_1124 gen_naca_1133
gen_naca_1139 gen_naca_1140 gen_naca_1172 gen_naca_1179 gen_naca_1184 gen_naca_1188 gen_naca_1193 gen_naca_1209
gen_naca_1212 gen_naca_1220 gen_naca_1253 gen_naca_1256 gen_naca_1286 gen_naca_1287 gen_naca_1291 gen_naca_1304
gen_naca_1307 gen_naca_1308 gen_naca_1309 gen_naca_1327 gen_naca_1344 gen_naca_1345 gen_naca_1349 gen_naca_1372
gen_naca_1387 gen_naca_1402 gen_naca_1407 gen_naca_1413 gen_naca_1414 gen_naca_1417 gen_naca_1433 gen_naca_1444
gen_naca_1449 gen_naca_1461 gen_naca_1464 gen_naca_1465 gen_naca_1479 gen_naca_1483 gen_naca_1493 gen_naca_1503
gen_naca_1543 gen_naca_1565 gen_naca_1567 gen_naca_1571 gen_naca_1572 gen_naca_1585 gen_naca_1586 gen_naca_1600
gen_naca_1602 gen_naca_1615 gen_naca_1621 gen_naca_1625 gen_naca_1641 gen_naca_1643 gen_naca_1654 gen_naca_1655
gen_naca_1675 gen_naca_1691 gen_naca_1692 gen_naca_1707 gen_naca_1713 gen_naca_1741 gen_naca_1748 gen_naca_1758
gen_naca_1774 gen_naca_1804 gen_naca_1808 gen_naca_1811 gen_naca_1817 gen_naca_1839 gen_naca_1846 gen_naca_1853
gen_naca_1856 gen_naca_1869 gen_naca_1873 gen_naca_1874 gen_naca_1875 gen_naca_1891 gen_naca_1894 gen_naca_1895
gen_naca_1898 gen_naca_1906 gen_naca_1928 gen_naca_1932 gen_naca_1941 gen_naca_1942 gen_naca_1950 gen_naca_1952
gen_naca_1967 gen_naca_1983 gen_naca_1991 gen_naca_1992 gen_naca_1995 gen_naca_1997 joukowski_0013 joukowski_0039
joukowski_0077 joukowski_0092 joukowski_0093 joukowski_0121 joukowski_0143 joukowski_0148 joukowski_0167
joukowski_0192 joukowski_0197 joukowski_0205 joukowski_0221 joukowski_0235 joukowski_0273 joukowski_0281
joukowski_0287 joukowski_0295 joukowski_0301 joukowski_0312 joukowski_0322 joukowski_0334 joukowski_0343
joukowski_0357 joukowski_0360 joukowski_0361 joukowski_0381 joukowski_0396 joukowski_0414 joukowski_0423
joukowski_0428 joukowski_0436 joukowski_0437 joukowski_0447 joukowski_0459 joukowski_0484 plate_0005 plate_0006
plate_0017 plate_0019 plate_0034 plate_0040 plate_0051 plate_0083 plate_0095 plate_0116 plate_0117 plate_0141
plate_0145 plate_0149 plate_0151 plate_0177 plate_0187 plate_0189 plate_0199 plate_0201 plate_0213 plate_0240
plate_0248 plate_0282 plate_0285 ag45ct02r ah79k132 ah79k135 as5046 avistar be50 boe106 clarkk clarkx clarym18 dae31
davis_corrected dga1182 du84132v e186 e212 e222 e332 e335 e336 e339 e477 e520 e625 e638 e639 e664 e71 e818 e854 e855
eh1070 eiffel371 fx05191 fx2 fx601261 fx61140 fx66a175 fx69h083 fx74130wp2 fx74130wp2mod fx74cl6140 fx75vg166
fx77w258 fx78pk188 fx84w140 giiie goe117 goe176 goe207 goe243 goe301 goe311 goe332 goe366 goe370 goe375 goe379
goe394 goe396 goe399 goe413 goe416a goe432 goe442 goe457 goe591 goe775 goe776 hh02 hq1012 hq1510 hq2511 hq2512 hq308
hq358 ht21 ist-mt1-21 j5012 kc135c m10 m16 m685 ma409 marske5 mh64 mrc-16 mrc-20 ms317 n6h10 naca0015 naca1412
naca4412 naca651212a06 naca652415a05 naca653218 naca664221 naca747a415 nacam18 nl722343 nlf415 oa212 rae104 raf32md
raf33 raf38 rc1264c rc12b3 rg1410 rg15 rg15a111 s4158 s9026 sc1095 sc1095r8 sd7034 sd7037 stf86361 usa35b usa45m
usa50
"""}


def read_airfoil_list(path):
    """Airfoil names from a text file (one per line, blank lines and lines starting with '#' ignored, '.dat' allowed), or
    from a list built into this file (BUILTIN_LISTS) when path is its name, or a file of that name that does not exist."""
    p = Path(path)
    if not p.is_file() and p.stem in BUILTIN_LISTS:
        names = BUILTIN_LISTS[p.stem].split()
        print(f"--airfoils: {len(set(names))} airfoil names from the list '{p.stem}' built into xfoil_core.py"
              + (f" (no file {p})" if str(path) != p.stem else ""))
        return set(names)
    if not p.is_file():
        raise SystemExit(f"--airfoils: file not found: {p} (built-in lists: {', '.join(BUILTIN_LISTS)})")
    names = [ln.strip() for ln in p.read_text(encoding="utf-8-sig").splitlines()]
    names = [n[:-4] if n.lower().endswith(".dat") else n for n in names if n and not n.startswith("#")]
    if not names:
        raise SystemExit(f"--airfoils: no airfoil names in {p}")
    if len(names) != len(set(names)):
        print(f"--airfoils: {len(names) - len(set(names))} repeated names in {p} (each airfoil is run once)")
    print(f"--airfoils: {len(set(names))} airfoil names read from {p}")
    return set(names)


def run_source(name, folder, ex, test_mode, reynolds, ncrit, retry=False, only=None):
    """Runs one airfoil folder; 'name' is the output tag (see output_tag). Returns the airfoil names it took."""
    print(f"\n[{name}] Stage 1/3: looking for airfoils in {folder}")
    files = sorted(folder.glob("*.dat"))
    if only is not None:
        n_all = len(files)
        files = [f for f in files if f.stem in only]
        print(f"[{name}] --airfoils: {len(files)} of the {n_all} airfoils in {folder} are on the list")
    if not files:
        print(f"[{name}] no .dat files to run, skipping")
        return set()
    jobs = [(f, re, ncrit) for f in files for re in reynolds]
    if test_mode:
        jobs = jobs[:: max(1, len(jobs) // TEST_CASES)][:TEST_CASES]
    print(f"[{name}] found {len(files)} airfoils -> {len(jobs)} cases "
          f"(Re {', '.join(f'{r:g}' for r in reynolds)}; Ncrit {ncrit:g}) x {len(ALPHAS)} angles")

    out_dir = TEST_OUT_DIR if test_mode else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    pdir = None if test_mode else out_dir / f"partial_{name}"
    if retry and not (pdir and (pdir / "meta.json").exists()):
        raise SystemExit(f"[{name}] nothing to retry: {pdir} does not exist. Run the first pass first (the same command "
                         f"without --retry-timeouts).")
    chunks = prepare_partial(pdir, fingerprint(files, reynolds, ncrit), name) if pdir else []
    best, tried = best_records(chunks)
    key = lambda job: (job[0].stem, float(job[1]))
    if retry:
        todo = [j for j in jobs if key(j) in best and best[key(j)][3] and tried[key(j)] < SESSION_TIMEOUT_S - 1e-9]
        prog_jobs, skipped = todo, 0
        print(f"[{name}] RETRY PASS: {len(todo)} of {len(jobs)} cases hit a time limit below {SESSION_TIMEOUT_S:g} s; "
              f"re-running only those (a result replaces the old one only if it has at least as many angles)")
        failed = timeouts = samples = 0
    else:
        todo = [j for j in jobs if key(j) not in best]
        prog_jobs, skipped = jobs, len(jobs) - len(todo)
        if skipped:
            print(f"[{name}] RESUMING: {skipped} of {len(jobs)} cases are already saved in {pdir}; {len(todo)} left")
        failed = sum(int(b[2] == 0) for b in best.values())
        timeouts = sum(int(b[3]) for b in best.values())
        samples = sum(b[2] for b in best.values())

    log_path = out_dir / f"run_log_{name}.csv"
    if not retry and not skipped and log_path.exists():  # fresh start: keep the old log under another name
        old = log_path.with_name(f"run_log_{name}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        log_path.rename(old)
        print(f"[{name}] earlier log kept as {old}")
    new_log = not log_path.exists()
    print(f"[{name}] Stage 2/3: running XFOIL on {MAX_WORKERS} workers (time limit {SESSION_TIMEOUT_S:g} s per sweep); "
          f"log: {log_path}")
    notes, pending, new_chunks = [], new_pending(), []
    t0 = last_draw = time.time()
    ends = sorted({j[0].stem: i for i, j in enumerate(prog_jobs)}.values())  # last case index of each airfoil
    with open(log_path, "a", newline="", encoding="utf-8") as logf:
        log = csv.writer(logf)
        if new_log:
            log.writerow(["airfoil", "re", "angles_found", "angles_kept_after_stall_cut", "seconds", "timeout",
                          "limit_s", "note"])

        def flush():
            nonlocal pending
            if not pending["case_airfoil"]:
                return
            arrays = pending_to_arrays(pending)
            if pdir:
                save_chunk(pdir, arrays)
            new_chunks.append(arrays)
            pending = new_pending()

        show_progress(name, skipped, len(prog_jobs), ends, failed, timeouts, samples, t0, "starting...", skipped)
        try:
            for i, (job, (rows, note, timed_out, secs)) in enumerate(
                    zip(todo, ex.map(run_case_timed, todo, chunksize=1)), 1):
                dat, re, _ = job
                timeouts += timed_out
                samples += len(rows)
                if not rows:
                    failed += 1
                    if len(notes) < 3:
                        notes.append(note)
                kept = len(stall_cut(rows))
                log.writerow([dat.stem, f"{re:g}", len(rows), kept, f"{secs:.1f}", int(bool(timed_out)),
                              f"{SESSION_TIMEOUT_S:g}", " ".join(note.split())])
                logf.flush()
                pending["case_airfoil"].append(dat.stem)
                pending["case_re"].append(float(re))
                pending["case_n"].append(len(rows))
                pending["case_timeout"].append(bool(timed_out))
                pending["case_limit"].append(float(SESSION_TIMEOUT_S))
                for alpha, cl, cd, cm, cp in rows:
                    for k, v in zip(CHUNK_KEYS, (dat.stem, re, ncrit, alpha, cl, cd, cm, cp)):
                        pending[k].append(v)
                if len(pending["case_airfoil"]) >= CHUNK_CASES:
                    flush()
                if time.time() - last_draw > 0.3 or i == len(todo):
                    show_progress(name, skipped + i, len(prog_jobs), ends, failed, timeouts, samples, t0,
                                  f"{dat.stem[:20]} Re={re:g}", skipped)
                    last_draw = time.time()
        finally:
            flush()  # also on Ctrl+C: keep what is finished
    print()

    print(f"[{name}] Stage 3/3: applying the stall rule (CLmax + {STALL_MARGIN_DEG} deg) and saving results")
    all_chunks = chunks + new_chunks
    best, tried = best_records(all_chunks)
    rec = {k: [] for k in CHUNK_KEYS}
    dropped = failed = timeouts = 0
    for dat, re, _ in jobs:                       # always in airfoil / Re order
        b = best.get(key((dat, re, None)))
        if b is None:
            continue
        ci, start, n, timed_out, _limit = b
        failed += int(n == 0)
        timeouts += int(timed_out)
        c, sl = all_chunks[ci], slice(start, start + n)
        keep = stall_mask(c["alpha"][sl], c["cl"][sl])
        dropped += int((~keep).sum())
        for k in CHUNK_KEYS:
            rec[k].append(c[k][sl][keep])
    rec = {k: (np.concatenate(v) if v else np.array([])) for k, v in rec.items()}
    rec["cp"] = rec["cp"].reshape(-1, 2 * NX)
    print(f"[{name}] stall rule: {dropped} rows dropped, {len(rec['alpha'])} kept")
    npz = out_dir / f"dataset_{name}.npz"
    csv_path = out_dir / f"coefficients_{name}.csv"
    np.savez_compressed(npz, xg=XG, **rec)
    table = pd.DataFrame({k: rec[k] for k in ("airfoil", "re", "ncrit", "alpha", "cl", "cd", "cm")})
    table.to_csv(csv_path, index=False)

    print(f"[{name}] DONE: {len(table)} samples from {table['airfoil'].nunique()} airfoils; of {len(jobs)} cases, "
          f"{failed} have no data and {timeouts} still end at a time limit; "
          f"{fmt_time(time.time() - t0)} in this run")
    print(f"[{name}] saved: {npz} and {csv_path}")
    if len(table):
        print(f"[{name}] alpha range converged: {table['alpha'].min():g} to {table['alpha'].max():g}")
        print(table.head(5).to_string(index=False))
    for n in notes:
        print(f"[{name}] example failure: {n}")
    if pdir:
        print(f"[{name}] partial files stay in {pdir} (delete that folder yourself when you no longer need it)")
    return {f.stem for f in files}


def run_all(test_mode, names, reynolds, ncrit, retry=False, subset_file=None):
    if not Path(XFOIL).exists():
        raise SystemExit(f"XFOIL not found at {XFOIL}")
    print(f"XFOIL: {XFOIL} | mode: {'TEST' if test_mode else 'FULL'} | sources: {names} | "
          f"Re: {[f'{r:g}' for r in reynolds]} | Ncrit: {ncrit:g} | workers: {MAX_WORKERS} | "
          f"time limit per sweep: {SESSION_TIMEOUT_S:g} s")
    only = read_airfoil_list(subset_file) if subset_file else None
    tags = {name: output_tag(name, ncrit, subset_file) for name in names}
    print("outputs: " + "; ".join(f"{n} -> dataset_{t}.npz" for n, t in tags.items()))
    taken = set()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for name in names:
            taken |= run_source(tags[name], SOURCES[name], ex, test_mode, reynolds, ncrit, retry, only) or set()
    if only is not None:
        missing = sorted(only - taken)
        print(f"\n--airfoils: {len(taken)} of {len(only)} listed airfoils were run"
              + (f"; NOT FOUND in {', '.join(str(SOURCES[n]) for n in names)}: {', '.join(missing)}" if missing else ""))
    print("\nAll done.")


def cli(test_mode: bool):
    """Command line: py run_full.py [uiuc] [gen] [--re 2e5 5e5 ...] [--ncrit 9] [--airfoils FILE] [--retry-timeouts]"""
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="*", help="uiuc and/or gen (default: both)")
    p.add_argument("--re", nargs="+", type=float, default=list(DEFAULT_RE),
                   help="Reynolds numbers, e.g. --re 2e5 5e5")
    p.add_argument("--ncrit", type=float, default=DEFAULT_NCRIT, help="XFOIL Ncrit")
    p.add_argument("--airfoils", default=None,
                   help="text file of airfoil names (one per line), or the name of a built-in list (subset_30pct): run "
                        "only these; outputs get their own name")
    p.add_argument("--retry-timeouts", action="store_true",
                   help="second pass: re-run only the saved cases that hit a SHORTER time limit than XFOIL_TIMEOUT_S")
    a = p.parse_args()
    if a.retry_timeouts and test_mode:
        p.error("--retry-timeouts only works with run_full.py")
    bad = [s for s in a.sources if s not in SOURCES]
    if bad:
        p.error(f"unknown source(s) {bad}; choose from {list(SOURCES)}")
    run_all(test_mode, a.sources or list(SOURCES), tuple(a.re), a.ncrit, a.retry_timeouts, a.airfoils)