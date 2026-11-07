"""
lsat_to_csv.py  -  read the UIUC low-speed airfoil tests (LSAT) data under data/lsat
and write ONE long table of the measured values.

What it does (plain words):
  1. Looks at every .txt and .dat file under data/lsat (skips the book text, readme, licence,
     coordinates and format files).
  2. Reads each "Airfoil: ..." block: the name, builder, comment, then each Reynolds-number
     run, either a DRAG table (alpha, Cl, Cd, spanwise Cd's) or a LIFT table (alpha, Cl, Cm).
  3. Marks lift points as 'up' (before the highest angle) or 'down' (after it), because the
     tests swept the angle up and then back down (hysteresis).
  4. Removes exact repeats (the one-airfoil files repeat what the big files hold).
  5. Writes data/lsat_measured.csv and data/lsat_summary.csv, and prints what it found,
     including every file it could not read, so nothing is dropped silently.

Run from the el_project folder:   py lsat_to_csv.py
(Optional: py lsat_to_csv.py <folder that contains data\\lsat>   - used for testing.)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
LSAT = ROOT / "data" / "lsat"
OUT_ALL = ROOT / "data" / "lsat_measured.csv"
OUT_SUM = ROOT / "data" / "lsat_summary.csv"

# files that are text/documentation, not data tables
SKIP_NAME = re.compile(r"^(ack|book|coord|format|gpl|manifest|manifesto|readme)\d*$")


def is_skipped(path):
    return bool(SKIP_NAME.match(path.stem.lower()))


def to_floats(line):
    """Return list of floats if EVERY token on the line is a number, else None."""
    toks = line.split()
    if not toks:
        return None
    try:
        return [float(t) for t in toks]
    except ValueError:
        return None


BAD_WORDS = ("trip", "gurney", "vortex", "obechi", "covering", "open bay", "zig")


def clean_flag(comment):
    """True only for a plain clean airfoil: comment starts with 'clean', no trips / gurney
    flap / vortex generators / surface coverings, and every flap angle given is 0."""
    c = str(comment).lower().replace("'", "").replace('"', "").strip()
    if not c.startswith("clean") or any(b in c for b in BAD_WORDS):
        return False
    flaps = re.findall(r"flap\s*=\s*(-?\d+\.?\d*)", c)
    return all(float(f) == 0 for f in flaps)


def split_airfoil(raw):
    """'SD7037 (E)' -> ('SD7037', 'E')"""
    raw = raw.strip()
    if raw.endswith(")") and "(" in raw:
        i = raw.rindex("(")
        return raw[:i].strip(), raw[i + 1:-1].strip()
    return raw, ""


def parse_file(path, volume):
    """Return (rows, warnings). rows = list of dicts, one per measured point."""
    rows, warns = [], []
    with open(path, "r", encoding="latin-1", errors="replace") as fh:
        # drop any "<--- note" annotation (only present in the format description)
        lines = [ln.split("<---")[0].rstrip("\r\n") for ln in fh]

    entry = ""          # name between '::::' separator lines in the big concatenated files
    af_raw = builder = comment = ""
    re_avg = np.nan
    n_expected = None
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        low = ln.lower()

        if ln.startswith("::::"):
            # separator, the next non-separator line is the original file name
            j = i + 1
            if j < len(lines) and not lines[j].strip().startswith("::::"):
                entry = lines[j].strip()
                i = j + 1
                if i < len(lines) and lines[i].strip().startswith("::::"):
                    i += 1          # closing separator line
                continue
        elif low.startswith("airfoil:"):
            af_raw = ln.split(":", 1)[1].strip()
            builder = comment = ""
            re_avg = np.nan
        elif low.startswith("builder:"):
            builder = ln.split(":", 1)[1].strip()
        elif low.startswith("comment:"):
            comment = ln.split(":", 1)[1].strip()
        elif low.startswith("average reynolds"):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            vals = to_floats(lines[j]) if j < len(lines) else None
            re_avg = vals[0] if vals else np.nan
            if not vals:
                warns.append(f"{path.name}:{i + 1} Reynolds number not readable")
            i = j
        elif low.startswith("number of angles"):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            vals = to_floats(lines[j]) if j < len(lines) else None
            n_expected = int(vals[0]) if vals else None
            i = j
        elif low.startswith("alpha") and "cl" in low:
            kind = "drag" if "cd" in low else ("lift" if "cm" in low else "unknown")
            data = []
            j = i + 1
            while j < len(lines):
                vals = to_floats(lines[j])
                if vals is None:
                    break
                data.append(vals)
                j += 1
            if kind == "unknown":
                warns.append(f"{path.name}:{i + 1} table header not recognised: {ln[:60]}")
            elif not data:
                warns.append(f"{path.name}:{i + 1} header with no data rows")
            else:
                if n_expected is not None and n_expected != len(data):
                    warns.append(
                        f"{path.name}:{i + 1} expected {n_expected} rows, read {len(data)}")
                alphas = [d[0] for d in data]
                imax = int(np.argmax(alphas))
                name, tag = split_airfoil(af_raw)
                for k, d in enumerate(data):
                    if len(d) < 3:
                        warns.append(f"{path.name}:{i + 2 + k} row has <3 numbers")
                        continue
                    rows.append(dict(
                        volume=volume, source_file=path.name, entry=entry,
                        airfoil=name, tag=tag, builder=builder, comment=comment,
                        re_avg=re_avg, kind=kind, idx=k,
                        sweep="up" if k <= imax else "down",
                        alpha=d[0], cl=d[1],
                        cd=d[2] if kind == "drag" else np.nan,
                        cm=d[2] if kind == "lift" else np.nan))
            i = j
            continue
        i += 1
    return rows, warns


def main():
    if not LSAT.is_dir():
        sys.exit(f"Folder not found: {LSAT}")

    files = sorted(p for p in LSAT.rglob("*") if p.is_file()
                   and p.suffix.lower() in (".txt", ".dat") and not is_skipped(p))
    print(f"Data folder: {LSAT}")
    print(f"Text files to read: {len(files)}")

    all_rows, all_warns, empty_files = [], [], []
    for p in files:
        volume = p.relative_to(LSAT).parts[0]
        rows, warns = parse_file(p, volume)
        if not rows:
            empty_files.append(str(p.relative_to(LSAT)))
        all_rows.extend(rows)
        all_warns.extend(warns)

    if not all_rows:
        sys.exit("No measured rows were read. Send me the file list so I can check the format.")

    df = pd.DataFrame(all_rows)
    df["is_clean"] = df["comment"].map(clean_flag)
    n_raw = len(df)
    key = ["volume", "airfoil", "tag", "comment", "re_avg", "kind", "alpha", "cl", "cd", "cm"]
    df = df.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    print(f"Rows read: {n_raw}   after removing exact repeats: {len(df)}")

    OUT_ALL.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_ALL, index=False)

    g = df.groupby(["volume", "airfoil", "tag", "comment", "kind"])
    summ = g.agg(n_points=("alpha", "size"), n_re_runs=("re_avg", "nunique"),
                 re_min=("re_avg", "min"), re_max=("re_avg", "max"),
                 alpha_min=("alpha", "min"), alpha_max=("alpha", "max"),
                 is_clean=("is_clean", "first")).reset_index()
    summ.to_csv(OUT_SUM, index=False)

    print("\n--- by volume (rows / airfoil names) ---")
    print(df.groupby("volume").agg(rows=("alpha", "size"), airfoils=("airfoil", "nunique"),
                                   lift_rows=("kind", lambda s: int((s == "lift").sum())),
                                   drag_rows=("kind", lambda s: int((s == "drag").sum()))
                                   ).to_string())
    print(f"\nTotal distinct airfoil names: {df['airfoil'].nunique()}")
    print(f"Reynolds (average) range: {df['re_avg'].min():.0f} to {df['re_avg'].max():.0f}")
    print(f"Alpha range: {df['alpha'].min():.2f} to {df['alpha'].max():.2f}")
    print(f"Lift rows with a Cm value: {int(df['cm'].notna().sum())}")

    cl = df[df["is_clean"]]
    print(f"\nClean rows (rule: starts with 'clean', no trip/gurney/vortex/covering, flaps = 0): "
          f"{len(cl)}   clean airfoil names: {cl['airfoil'].nunique()}")
    print(f"  clean Cm rows: {int(cl['cm'].notna().sum())}   clean Cd rows: {int(cl['cd'].notna().sum())}")

    print("\n--- most common comments (check for flaps, trips, ice, etc.) ---")
    print(df.drop_duplicates(["volume", "airfoil", "tag", "comment"])["comment"]
            .value_counts().head(40).to_string())

    if empty_files:
        print(f"\n--- {len(empty_files)} files gave NO rows (maybe a different format, or just coordinates) ---")
        for f in empty_files[:25]:
            print("  ", f)
        if len(empty_files) > 25:
            print(f"   ... and {len(empty_files) - 25} more")
    if all_warns:
        print(f"\n--- {len(all_warns)} warnings (first 25) ---")
        for w in all_warns[:25]:
            print("  ", w)

    print(f"\nWrote {OUT_ALL}\nWrote {OUT_SUM}")


if __name__ == "__main__":
    main()