"""Generate synthetic NACA 4-digit airfoils (Selig format) into data/airfoils_gen."""
from pathlib import Path

import numpy as np
import pandas as pd

N = 2000       # number of airfoils to generate
SEED = 0       # fixed seed -> reproducible set
NPTS = 100     # points per surface
OUT = Path("data/airfoils_gen")
PARAMS_CSV = Path("data/gen_params.csv")


def naca4(m: float, p: float, t: float, n: int = NPTS):
    """NACA 4-digit coordinates (closed TE), ordered upper TE -> LE -> lower TE."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))  # LE (0) -> TE (1)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                  + 0.2843 * x**3 - 0.1036 * x**4)
    if m == 0:
        yc = dyc = np.zeros_like(x)
    else:
        fore = x < p
        yc = np.where(fore, m / p**2 * (2 * p * x - x**2),
                      m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(fore, 2 * m / p**2 * (p - x),
                       2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return (np.concatenate([xu[::-1], xl[1:]]),
            np.concatenate([yu[::-1], yl[1:]]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("gen_naca_*.dat"):  # clear stale files from earlier runs
        old.unlink()

    rng = np.random.default_rng(SEED)
    params = []
    for i in range(N):
        m = 0.0 if rng.random() < 0.2 else rng.uniform(0.005, 0.06)  # camber
        p = rng.uniform(0.2, 0.6)                                    # camber position
        t = rng.uniform(0.06, 0.21)                                  # thickness
        name = f"gen_naca_{i:04d}"
        x, y = naca4(m, p, t)
        lines = [name] + [f"{a:.6f} {b:.6f}" for a, b in zip(x, y)]
        (OUT / f"{name}.dat").write_text("\n".join(lines) + "\n")
        params.append((name, m, p, t))

    pd.DataFrame(params, columns=["airfoil", "m", "p", "t"]).to_csv(PARAMS_CSV, index=False)
    print(f"{N} airfoils written to {OUT}")


if __name__ == "__main__":
    main()