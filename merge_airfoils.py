"""Copy the new airfoils (data/airfoils_new/<family>/*.dat) into data/airfoils_gen next to the NACA ones.

Files from an earlier copy of the same families are removed first, so a rerun never leaves stale shapes.
The NACA files (gen_naca_*.dat) are never removed. UIUC airfoils and data/airfoils_new are not changed.
Run:  py merge_airfoils.py
"""
import shutil
from pathlib import Path

NEW = Path("data/airfoils_new")
GEN = Path("data/airfoils_gen")


def main():
    files = sorted(NEW.glob("*/*.dat"))
    if not files:
        raise SystemExit(f"no .dat files under {NEW}\\<family>; run gen_new_airfoils.py first")
    GEN.mkdir(parents=True, exist_ok=True)
    families = sorted({f.parent.name for f in files})
    removed = sum(1 for fam in families for old in GEN.glob(f"{fam}_*.dat") if old.unlink() is None)
    before = len(list(GEN.glob("*.dat")))
    counts = {}
    for f in files:
        shutil.copy2(f, GEN / f.name)
        counts[f.parent.name] = counts.get(f.parent.name, 0) + 1
    print(f"removed {removed} old copies of the new families")
    print(f"{GEN}: {before} airfoils before copying, {len(list(GEN.glob('*.dat')))} now")
    for family, n in counts.items():
        print(f"  copied {n:>5} {family}")


main()