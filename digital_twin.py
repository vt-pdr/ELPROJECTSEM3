"""digital_twin.py - the offline digital twin for ONE tunnel foil: its real tap positions in, full Cp curve,
normal force, pitching moment and uncertainty out. Uses the functions and settings of ml_cohort.py.

Run, in this order:
   py digital_twin.py selftest                       checks of the maths; needs no data files
   py digital_twin.py template                       writes two EXAMPLE files that show the formats (data\\twin)
   py digital_twin.py train --taps data\\twin\\tap_map.csv        trains the twin for that tap map (long run)
   py digital_twin.py demo                           SIMULATED tunnel file cut from XFOIL test curves, to try the next steps
   py digital_twin.py predict --data data\\twin\\tunnel.csv                 Cp curve and forces for every run
   py digital_twin.py predict --data data\\twin\\tunnel.csv --withhold 5   + the withheld-tap validation
   py digital_twin.py finetune --data data\\twin\\tunnel.csv              optional: adapt the twin to the tunnel data
   options: --passes N (train), --model FILE (predict, finetune), --repeats N (withheld-tap validation)

THE TWO INPUT FILES (plain CSV, made by you; `template` writes examples):
   tap map:  one line per tap:  tap,x_c,surface     tap = any name; x_c = position / chord (0..1); surface = upper or lower
   tunnel:   one line per reading:  run,tap,cp      plus, optional and the same on every line of a run:
             alpha_deg (angle of attack), cl_balance, cm_balance (force-balance values)
   A tap that is missing or empty in a run is treated as a broken tap for that run (and listed), not as an error.

WHAT THE TWIN IS: the mlp of ml_cohort.py with three changes needed for a real foil.
  1. Real tap positions. The stored XFOIL curves are interpolated to the exact tap positions (linear in the angle
     t = arccos(1 - 2x), in which the stored points are evenly spaced), so the taps need not sit on stored points.
  2. Broken or withheld taps. In training, a random share of the taps (0 to DROP_MAX) is hidden in every case and
     the network is told which ones. One network therefore works with any subset of the taps.
  3. Uncertainty. TWIN_SEEDS networks are trained; their disagreement is calibrated on the validation airfoils
     (same method as ml_cohort.py) to a bound that held for COVERAGE of XFOIL validation cases. Two factors are
     kept: one for runs with all taps, a larger one (found with DROP_MAX of the taps hidden) for runs with missing taps.
VALIDATION ON TUNNEL DATA:
  withheld taps: N taps are hidden, the curve is predicted from the rest and compared with the hidden readings;
     repeated with different hidden taps. Printed next to two simple methods (straight line between the
     neighbouring taps; the mean training curve), with the error and bias of every tap.
  force balance: CN is turned into lift with CL = CN x cos(alpha). This leaves out the chordwise force
     (CL = CN cos(alpha) - CA sin(alpha)), which cannot be found from the taps alone; the difference to the
     balance therefore grows with the angle. CM is about the quarter chord, nose-up positive: the balance value
     must use the same point and sign, which this script cannot check.
NOT IN THIS SCRIPT, and why: the angle offset alpha0. The twin never uses the angle of attack as an input, so
  an offset has nothing to act on; it only enters the CL = CN x cos(alpha) step, where it cannot be found reliably.
  It needs a model that takes the angle as an input, which is a design decision still open.
finetune (optional, sim-to-real): only the last layer of every network is adapted, on tunnel runs, by hiding taps
  and predicting them. Every FT_CHECK_EVERY-th run is kept out and the withheld-tap error on those runs is
  printed before and after. The adapted model is saved to a separate file, and ONLY if it is better there.
  The kept-out runs are of the same foils, so this shows adaptation to these foils, not to new ones.

Reads: the files above, data\\ml_splits.csv and the dataset_*.npz files (train, demo). Changes none of them.
Writes (all in data\\twin): twin_model.pt, twin_cp.csv, twin_forces.csv, twin_withheld.csv, twin_model_finetuned.pt,
  tap_map_EXAMPLE.csv, tunnel_EXAMPLE.csv, tunnel_DEMO.csv.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ml_cohort as mc

# =====================================================================================================
# 0. SETTINGS (everything else, e.g. network size and training noise, is taken from ml_cohort.py)
# =====================================================================================================
TWIN_DIR = Path("data/twin")
MODEL_PT = TWIN_DIR / "twin_model.pt"
FINETUNED_PT = TWIN_DIR / "twin_model_finetuned.pt"
TWIN_SEEDS = (0, 1, 2, 3, 4)                       # networks in the twin
DROP_MAX = 0.30                                    # in training, up to this share of the taps is hidden per case
MIN_TAPS = 4                                       # fewest taps a tap map may have
WITHHOLD_REPEATS = 20                              # different sets of hidden taps in the withheld-tap validation
FT_CHECK_EVERY = 4                                 # finetune: every 4th run is kept out for the check
FT_MIN_RUNS = 8                                    # finetune: fewest runs it will work with
FT_STEPS = 300                                     # finetune: training steps
FT_LR = 1e-4                                       # finetune: step size
FT_HIDE = 0.2                                      # finetune: share of the taps hidden in every step
SURFACES = ("upper", "lower")


# =====================================================================================================
# 1. FILES - WHY: the formats are fixed here, and everything that is skipped or unusual is printed.
# =====================================================================================================
def read_tap_map(path):
    """-> table with tap (text), x_c, surface; stops with a clear message if the file is not usable."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run  py digital_twin.py template  to see the format.")
    t = pd.read_csv(path, dtype=str)
    t.columns = [c.strip().lower() for c in t.columns]
    if not {"tap", "x_c", "surface"} <= set(t.columns):
        raise SystemExit(f"{path}: the first line must be  tap,x_c,surface  (found: {', '.join(t.columns)})")
    t = t[["tap", "x_c", "surface"]].apply(lambda c: c.str.strip())
    t["surface"] = t.surface.str.lower()
    t["x_c"] = pd.to_numeric(t.x_c, errors="coerce")
    bad = t[t.tap.isna() | (t.tap == "") | t.x_c.isna() | ~t.x_c.between(0, 1) | ~t.surface.isin(SURFACES) | t.tap.duplicated(keep=False)]
    if len(bad):
        raise SystemExit(f"{path}: {len(bad)} unusable line(s) (empty or repeated tap name, x_c not a number in 0..1, "
                         f"or surface not upper/lower):\n{bad.to_string()}")
    if len(t) < MIN_TAPS:
        raise SystemExit(f"{path}: only {len(t)} taps; at least {MIN_TAPS} are needed")
    same = t[t.duplicated(["x_c", "surface"], keep=False)]
    if len(same):
        print(f"[taps] NOTE: {len(same)} taps share a position with another tap:\n{same.to_string()}")
    return t.reset_index(drop=True)


def read_tunnel(path, taps):
    """-> (readings: runs x taps with NaN where a tap has no reading, table of the runs with the optional columns)."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run  py digital_twin.py template  to see the format.")
    d = pd.read_csv(path, dtype=str)
    d.columns = [c.strip().lower() for c in d.columns]
    if not {"run", "tap", "cp"} <= set(d.columns):
        raise SystemExit(f"{path}: the first line must contain  run,tap,cp  (found: {', '.join(d.columns)})")
    d["run"], d["tap"] = d.run.str.strip(), d.tap.str.strip()
    unknown = sorted(set(d.tap.dropna()) - set(taps))
    if unknown:
        raise SystemExit(f"{path}: {len(unknown)} tap name(s) are not in the tap map of the model: {unknown[:20]}")
    twice = d[d.duplicated(["run", "tap"], keep=False)]
    if len(twice):
        raise SystemExit(f"{path}: {len(twice)} lines give the same tap twice in one run, e.g.:\n{twice.head(10).to_string()}")
    cp = pd.to_numeric(d.cp, errors="coerce")
    unreadable = d[cp.isna() & d.cp.notna() & (d.cp.str.strip() != "")]
    if len(unreadable):
        print(f"[data] {len(unreadable)} Cp value(s) are not numbers and are treated as missing, e.g.:\n{unreadable.head(5).to_string()}")
    runs = list(dict.fromkeys(d.run))
    y = d.assign(cp=cp).pivot(index="run", columns="tap", values="cp").reindex(index=runs, columns=list(taps)).to_numpy(dtype=np.float32)
    info = pd.DataFrame({"run": runs})
    for c in ("alpha_deg", "cl_balance", "cm_balance"):
        if c in d.columns:
            v = pd.to_numeric(d[c], errors="coerce").groupby(d.run, sort=False)
            if (v.nunique() > 1).any():
                raise SystemExit(f"{path}: column {c} changes within a run: {list(v.nunique()[v.nunique() > 1].index[:10])}")
            info[c] = v.first().reindex(runs).to_numpy()
    n_missing = np.isnan(y).sum(axis=1)
    print(f"[data] {path}: {len(runs)} runs, {len(taps)} taps in the model; optional columns found: "
          f"{[c for c in info.columns if c != 'run'] or 'none'}")
    if n_missing.any():
        print(f"[data] {int((n_missing > 0).sum())} run(s) have taps without a reading (treated as broken taps); "
              f"taps most often missing: {pd.Series(np.isnan(y).sum(axis=0), index=list(taps)).sort_values(ascending=False).head(5).to_dict()}")
    return y, info


def interpolation_matrix(x_c, surface, xg):
    """W with (curve @ W.T) = the curve at the tap positions. Linear in the angle t = arccos(1 - 2x), per surface."""
    tg = np.arccos(np.clip(1.0 - 2.0 * xg, -1.0, 1.0))
    w = np.zeros((len(x_c), 2 * mc.NX))
    for i, (x, s) in enumerate(zip(x_c, surface)):
        t = np.arccos(np.clip(1.0 - 2.0 * x, -1.0, 1.0))
        j = int(np.clip(np.searchsorted(tg, t, side="right") - 1, 0, mc.NX - 2))
        f = (t - tg[j]) / (tg[j + 1] - tg[j])
        off = 0 if s == "upper" else mc.NX
        w[i, off + j], w[i, off + j + 1] = 1.0 - f, f
    return w


# =====================================================================================================
# 2. THE MODEL - the mlp of ml_cohort.py with "which taps are present" as a second input
# =====================================================================================================
def build_net(torch, n_taps, hidden, n_out):
    sizes = (2 * n_taps,) + tuple(hidden)
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
    return torch.nn.Sequential(*layers, torch.nn.Linear(sizes[-1], n_out))


def net_input(torch, readings, mu_t, in_t):
    """readings: rows x taps tensor with NaN for hidden taps -> [scaled readings (0 where hidden), present yes/no]."""
    present = ~torch.isnan(readings)
    return torch.cat([torch.where(present, (readings - mu_t) / in_t, torch.zeros_like(readings)), present.float()], dim=1)


def train_twin(torch, dev, t_train, w, mu, cov, val_cp, seed, log, max_passes, noise=mc.TRAIN_NOISE, hidden=mc.MLP_HIDDEN,
               batch=mc.MLP_BATCH, patience=mc.MLP_PATIENCE):
    """Train ONE network of the twin. -> (network, record of the training)."""
    torch.manual_seed(1000 * mc.SEED + seed)
    k = len(w)
    net = build_net(torch, k, hidden, t_train.shape[1]).to(dev)
    out_scale = float(np.sqrt(np.trace(cov) / len(cov)))
    t_w = torch.as_tensor(w, dtype=torch.float32, device=dev)
    t_mu = torch.as_tensor(mu, dtype=torch.float32, device=dev)
    mu_t = torch.as_tensor(w @ mu, dtype=torch.float32, device=dev)
    in_t = torch.as_tensor(np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w)) + 1e-6, dtype=torch.float32, device=dev)
    vx = net_input(torch, torch.as_tensor(val_readings(val_cp, w, noise), device=dev), mu_t, in_t)
    vt = torch.as_tensor(np.ascontiguousarray(val_cp, dtype=np.float32), device=dev)

    def batch_loss(rows):
        r = rows @ t_w.T + noise * torch.randn(len(rows), k, device=dev)
        hide = torch.rand(len(rows), k, device=dev) < DROP_MAX * torch.rand(len(rows), 1, device=dev)
        return ((net(net_input(torch, r.masked_fill(hide, float("nan")), mu_t, in_t)) - (rows - t_mu) / out_scale) ** 2).mean()

    rec = mc.fit_network(torch, net, t_train, batch_loss, lambda: ((t_mu + out_scale * net(vx) - vt) ** 2).mean(),
                         log, batch, mc.MLP_LR, max_passes, patience)
    return net, rec


def val_readings(cp, w, noise, hide=None, key=0):
    """Fixed noisy tap readings of the rows of cp, with a random share (0..DROP_MAX, or exactly `hide`) hidden."""
    rng = np.random.default_rng([mc.SEED, 80, key])
    y = (cp.astype(np.float64) @ w.T + noise * rng.standard_normal((len(cp), len(w)))).astype(np.float32)
    share = rng.uniform(0, DROP_MAX, (len(cp), 1)) if hide is None else hide
    y[rng.uniform(size=y.shape) < share] = np.nan
    return y


def save_model(torch, path, nets, m):
    torch.save({**{k: (torch.tensor(np.asarray(v)) if isinstance(v, np.ndarray) else v) for k, v in m.items() if k != "nets"},
                "states": [{k: v.cpu() for k, v in n.state_dict().items()} for n in nets]}, path)


def load_model(torch, dev, path):
    """-> dictionary with the networks, the tap map and all numbers needed to use them."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. Train the twin first:  py digital_twin.py train --taps data\\twin\\tap_map.csv")
    m = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("w", "mu", "in_scale", "xg", "x_c"):
        m[k] = m[k].numpy().astype(np.float64)
    m["nets"] = []
    for state in m.pop("states"):
        net = build_net(torch, len(m["taps"]), m["hidden"], len(m["mu"]))
        net.load_state_dict(state)
        m["nets"].append(net.to(dev).eval())
    return m


def predict(torch, dev, m, y, chunk=20_000):
    """y: runs x taps (NaN = no reading) -> curves of every network (networks x runs x 100), in Cp."""
    mu_t = torch.as_tensor(m["w"] @ m["mu"], dtype=torch.float32, device=dev)
    in_t = torch.as_tensor(m["in_scale"], dtype=torch.float32, device=dev)
    out = np.empty((len(m["nets"]), len(y), len(m["mu"])))
    for s in range(0, len(y), chunk):
        x = net_input(torch, torch.tensor(np.asarray(y[s:s + chunk], dtype=np.float32), device=dev), mu_t, in_t)
        with torch.no_grad():
            out[:, s:s + chunk] = np.stack([n(x).cpu().numpy() for n in m["nets"]]).astype(np.float64) * m["out_scale"] + m["mu"]
    return out


def mean_and_spread(p):
    """-> (average curve, disagreement per run = RMS over the curve of the spread of the networks)."""
    return p.mean(axis=0), np.sqrt(p.var(axis=0).mean(axis=1))


# =====================================================================================================
# 3. COMMANDS
# =====================================================================================================
def cmd_template():
    TWIN_DIR.mkdir(parents=True, exist_ok=True)
    x_up, x_lo = np.round(np.linspace(0.03, 0.95, 22), 3), np.round(np.linspace(0.05, 0.95, 11), 3)
    taps = pd.DataFrame({"tap": [f"U{i + 1}" for i in range(22)] + [f"L{i + 1}" for i in range(11)],
                         "x_c": np.r_[x_up, x_lo], "surface": ["upper"] * 22 + ["lower"] * 11})
    taps.to_csv(TWIN_DIR / "tap_map_EXAMPLE.csv", index=False)
    rows = [{"run": r, "tap": t, "cp": 0.0, "alpha_deg": a, "cl_balance": "", "cm_balance": ""}
            for r, a in (("run001", 0.0), ("run002", 4.0)) for t in taps.tap]
    pd.DataFrame(rows).to_csv(TWIN_DIR / "tunnel_EXAMPLE.csv", index=False)
    print(f"written: {TWIN_DIR / 'tap_map_EXAMPLE.csv'} and {TWIN_DIR / 'tunnel_EXAMPLE.csv'}\n"
          "They only show the FORMAT. The tap positions (22 upper, 11 lower, evenly spaced) and the Cp values (0) are\n"
          "placeholders, NOT the tunnel foil. Save your own files as tap_map.csv and tunnel.csv with the measured values.")


def cmd_train(tap_path, max_passes):
    t0 = time.time()
    taps = read_tap_map(tap_path)
    print(f"[taps] {len(taps)} taps: {int((taps.surface == 'upper').sum())} upper, {int((taps.surface == 'lower').sum())} lower; "
          f"x/c from {taps.x_c.min():g} to {taps.x_c.max():g}")
    torch, dev = mc.load_torch()
    train, ev, meta, xg = mc.load("logical")
    is_val = (meta.split == "val").to_numpy()
    mu, cov, _, _ = mc.train_statistics(train)
    w = interpolation_matrix(taps.x_c.to_numpy(), taps.surface.to_numpy(), xg)
    t_train = torch.from_numpy(train).to(dev)
    print(f"[twin] training rows {len(train)}; PyTorch {torch.__version__}, device {dev}; {len(TWIN_SEEDS)} networks, "
          f"hidden layers {mc.MLP_HIDDEN}, training noise {mc.TRAIN_NOISE}, up to {DROP_MAX:.0%} of the taps hidden, at most {max_passes} passes")
    nets = []
    for j, s in enumerate(TWIN_SEEDS, 1):
        net, rec = train_twin(torch, dev, t_train, w, mu, cov, ev[is_val], s, f"[twin] network {j}/{len(TWIN_SEEDS)}:", max_passes)
        nets.append(net)
        print(f"\r[twin] network {j}/{len(TWIN_SEEDS)}: {rec['passes']} passes, best was pass {rec['best_pass']}, validation Cp RMSE "
              f"{rec['val_rmse']:.4f}, {rec['s_per_pass']:.1f} s per pass, {time.time() - t0:.0f} s so far" +
              (" (stopped by the pass limit, not by the stopping rule)" if rec["limit"] else "") + " " * 20)
    m = {"taps": list(taps.tap), "x_c": taps.x_c.to_numpy(), "surface": list(taps.surface), "w": w, "mu": mu,
         "in_scale": np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w)) + 1e-6, "out_scale": float(np.sqrt(np.trace(cov) / len(cov))),
         "xg": xg.astype(np.float64), "hidden": list(mc.MLP_HIDDEN), "train_noise": mc.TRAIN_NOISE, "drop_max": DROP_MAX,
         "coverage": mc.COVERAGE, "torch": str(torch.__version__), "finetuned": False, "nets": nets}
    # calibration on the validation airfoils, then the scores on the test splits (XFOIL data, never tunnel data)
    rows = []
    for name, hide in (("all taps", 0.0), (f"{DROP_MAX:.0%} of the taps hidden", DROP_MAX)):
        mean, spread = mean_and_spread(predict(torch, dev, m, val_readings(ev, w, mc.TRAIN_NOISE, hide, key=1)))
        e = np.sqrt(((mean - ev) ** 2).mean(axis=1))
        key = "calib_factor" if hide == 0.0 else "calib_factor_missing"
        m[key] = float(np.quantile(e[is_val] / np.maximum(spread[is_val], 1e-12), mc.COVERAGE))
        cn, cm = mc.force_integrals(mean, xg)
        tn, tm = mc.force_integrals(ev, xg)
        for split in pd.unique(meta.split):
            k = (meta.split == split).to_numpy()
            rows.append({"taps used": name, "split": split, "Cp RMSE": np.sqrt((e[k] ** 2).mean()), "CN RMSE": np.sqrt(((cn - tn)[k] ** 2).mean()),
                         "CM RMSE": np.sqrt(((cm - tm)[k] ** 2).mean()),
                         "covered": float((e[k] <= m[key] * np.maximum(spread[k], 1e-12)).mean())})
    print(f"\n=== twin on XFOIL data (noise {mc.TRAIN_NOISE}); calibration factors from 'val': {m['calib_factor']:.2f} with all taps, "
          f"{m['calib_factor_missing']:.2f} with {DROP_MAX:.0%} hidden ===\n"
          f"(covered = share of cases with Cp error <= factor x spread; it should be near {mc.COVERAGE:.2f})")
    print(pd.DataFrame(rows).set_index(["taps used", "split"]).round(4).to_string())
    TWIN_DIR.mkdir(parents=True, exist_ok=True)
    save_model(torch, MODEL_PT, nets, m)
    print(f"\nsaved: {MODEL_PT}; total time {time.time() - t0:.0f} s")


def cmd_demo():
    """A SIMULATED tunnel file: XFOIL curves of one UIUC test airfoil at the taps of the trained model, plus noise."""
    torch, dev = mc.load_torch()
    m = load_model(torch, dev, MODEL_PT)
    sp = pd.read_csv(mc.md.SPLITS_CSV)
    z = np.load(mc.md.UIUC_NPZ)
    names = sorted(set(sp.airfoil[sp.split_logical == "test_uiuc"]) & set(z["airfoil"]))
    if not names:
        raise SystemExit("no UIUC test airfoil with XFOIL rows found")
    k = np.flatnonzero((z["airfoil"] == names[len(names) // 2]) & (z["re"] == 200000.0) & np.isfinite(z["cp"]).all(axis=1))
    k = k[np.argsort(z["alpha"][k])][::2]
    cp = z["cp"][k].astype(np.float64)
    y = cp @ m["w"].T + mc.TRAIN_NOISE * np.random.default_rng([mc.SEED, 90]).standard_normal((len(k), len(m["taps"])))
    cn, cm = mc.force_integrals(cp, m["xg"])
    rows = [{"run": f"demo{i + 1:03d}", "tap": t, "cp": round(float(y[i, j]), 5), "alpha_deg": float(z["alpha"][k[i]]),
             "cl_balance": round(float(z["cl"][k[i]]), 5), "cm_balance": round(float(z["cm"][k[i]]), 5)}
            for i in range(len(k)) for j, t in enumerate(m["taps"])]
    path = TWIN_DIR / "tunnel_DEMO.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"written: {path} ({len(k)} runs). SIMULATED: XFOIL curves of UIUC test airfoil '{names[len(names) // 2]}' at Re 200000 "
          f"with noise {mc.TRAIN_NOISE}; cl_balance and cm_balance are XFOIL's CL and CM, not measurements.\n"
          f"Try:  py digital_twin.py predict --data {path} --withhold 5")


def withheld_errors(torch, dev, m, y, n_hide, repeats, key=0):
    """Hide n_hide of the available taps of every run, predict them from the rest; `repeats` different choices.
    -> table with one line per hidden reading: run index, tap index, measured, twin, straight line, mean curve."""
    rng = np.random.default_rng([mc.SEED, 95, key])
    surf, x = np.array(m["surface"]), m["x_c"]
    out = []
    for _ in range(repeats):
        hidden = np.zeros(y.shape, dtype=bool)
        for i in range(len(y)):
            have = np.flatnonzero(~np.isnan(y[i]))
            hidden[i, rng.choice(have, min(n_hide, max(len(have) - MIN_TAPS, 0)), replace=False)] = True
        shown = np.where(hidden, np.nan, y)
        twin = predict(torch, dev, m, shown).mean(axis=0) @ m["w"].T
        for i, j in zip(*np.nonzero(hidden)):
            keep = ~np.isnan(shown[i]) & (surf == surf[j])
            order = np.argsort(x[keep])
            line = np.interp(x[j], x[keep][order], shown[i, keep][order]) if keep.any() else np.nan
            out.append((i, j, y[i, j], twin[i, j], line, (m["w"] @ m["mu"])[j]))
    return pd.DataFrame(out, columns=["run", "tap", "measured", "twin", "line", "mean_curve"])


def cmd_predict(data_path, model_path, n_hide, repeats):
    torch, dev = mc.load_torch()
    m = load_model(torch, dev, model_path)
    y, info = read_tunnel(data_path, m["taps"])
    print(f"[twin] model {model_path}: {len(m['taps'])} taps, {len(m['nets'])} networks" + (", fine-tuned on tunnel data" if m["finetuned"] else ""))
    few = (~np.isnan(y)).sum(axis=1) < (1 - m["drop_max"]) * len(m["taps"])
    if few.any():
        print(f"[twin] WARNING: {int(few.sum())} run(s) have more than {m['drop_max']:.0%} of the taps missing; the twin was not "
              f"trained for that and its result there is not reliable: {list(info.run[few][:10])}")
    p = predict(torch, dev, m, y)
    mean, spread = mean_and_spread(p)
    xg = m["xg"]
    cn_all, cm_all = zip(*(mc.force_integrals(q, xg) for q in p))
    cn, cm = mc.force_integrals(mean, xg)
    f = info.copy()
    f["taps_used"] = (~np.isnan(y)).sum(axis=1)
    f["cn"], f["cn_spread"], f["cm"], f["cm_spread"] = cn, np.std(cn_all, axis=0), cm, np.std(cm_all, axis=0)
    f["cp_spread"] = spread
    f["cp_error_bound"] = np.where(f.taps_used == len(m["taps"]), m["calib_factor"], m["calib_factor_missing"]) * spread
    if "alpha_deg" in f:
        f["cl_from_cn"] = cn * np.cos(np.radians(f.alpha_deg))
        if "cl_balance" in f:
            f["cl_difference"] = f.cl_from_cn - f.cl_balance
    if "cm_balance" in f:
        f["cm_difference"] = f.cm - f.cm_balance
    TWIN_DIR.mkdir(parents=True, exist_ok=True)
    f.to_csv(TWIN_DIR / "twin_forces.csv", index=False)
    pd.DataFrame({"run": np.repeat(info.run.to_numpy(), 2 * mc.NX), "surface": np.tile(np.repeat(SURFACES, mc.NX), len(y)),
                  "x_c": np.tile(np.r_[xg, xg], len(y)), "cp": mean.ravel(), "cp_spread": p.std(axis=0).ravel()}
                 ).to_csv(TWIN_DIR / "twin_cp.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n=== forces per run (first 12 of {len(f)}) ===\n(cn_spread, cm_spread, cp_spread: disagreement of the networks, NOT calibrated. "
          f"cp_error_bound = {m['calib_factor']:.2f} x cp_spread\n ({m['calib_factor_missing']:.2f} x for runs with missing taps): "
          f"the Cp RMS error of the curve was below it in {m['coverage']:.0%} of XFOIL validation cases;\n whether that holds in the tunnel is not known.)")
    print(f.head(12).round(4).to_string(index=False))
    for c, label in (("cl_difference", "CL from CN x cos(alpha) minus balance CL"), ("cm_difference", "twin CM minus balance CM")):
        if c in f and f[c].notna().any():
            print(f"{label}: mean {f[c].mean():+.4f}, RMS {np.sqrt((f[c] ** 2).mean()):.4f} over {int(f[c].notna().sum())} runs")
    print(f"saved: {TWIN_DIR / 'twin_forces.csv'} and {TWIN_DIR / 'twin_cp.csv'}")
    if n_hide:
        limit = int(m["drop_max"] * len(m["taps"]))
        if not 1 <= n_hide <= limit:
            raise SystemExit(f"--withhold must be between 1 and {limit} (the twin was trained with up to {m['drop_max']:.0%} of the taps hidden)")
        e = withheld_errors(torch, dev, m, y, n_hide, repeats)
        if not len(e):
            raise SystemExit("no tap could be withheld: too few taps with readings")
        rms = lambda c: float(np.sqrt(((e[c] - e.measured) ** 2).mean()))
        print(f"\n=== withheld-tap validation: {n_hide} taps hidden per run, {repeats} different choices, {len(e)} hidden readings ===\n"
              f"Cp RMS error at the hidden taps:  twin {rms('twin'):.4f} | straight line between neighbouring taps {rms('line'):.4f} | "
              f"mean training curve {rms('mean_curve'):.4f}")
        e["err"] = e.twin - e.measured
        per = e.groupby("tap").agg(times_hidden=("err", "size"), bias=("err", "mean"), rms=("err", lambda v: np.sqrt((v ** 2).mean())))
        per.insert(0, "x_c", m["x_c"][per.index])
        per.insert(0, "surface", np.array(m["surface"])[per.index])
        per.index = np.array(m["taps"])[per.index]
        per.rename_axis("tap").to_csv(TWIN_DIR / "twin_withheld.csv")
        print("per tap (bias = twin minus measured; a large bias at one tap points to that tap or to a real difference there); worst 8:")
        print(per.sort_values("rms", ascending=False).head(8).round(4).to_string())
        print(f"saved: {TWIN_DIR / 'twin_withheld.csv'} (all taps)")


def cmd_finetune(data_path, model_path):
    torch, dev = mc.load_torch()
    m = load_model(torch, dev, model_path)
    if m["finetuned"]:
        raise SystemExit(f"{model_path} is already fine-tuned; start from {MODEL_PT}")
    y, info = read_tunnel(data_path, m["taps"])
    if len(y) < FT_MIN_RUNS:
        raise SystemExit(f"only {len(y)} runs; fine-tuning needs at least {FT_MIN_RUNS}")
    check = np.arange(len(y)) % FT_CHECK_EVERY == FT_CHECK_EVERY - 1
    n_hide = max(1, int(FT_HIDE * len(m["taps"])))
    score = lambda: float(np.sqrt(((lambda e: (e.twin - e.measured) ** 2)(withheld_errors(torch, dev, m, y[check], n_hide, WITHHOLD_REPEATS, key=1))).mean()))
    before = score()
    states = [{k: v.clone() for k, v in n.state_dict().items()} for n in m["nets"]]
    t_y = torch.tensor(y[~check], device=dev)
    t_w = torch.as_tensor(m["w"], dtype=torch.float32, device=dev)
    t_mu = torch.as_tensor(m["mu"], dtype=torch.float32, device=dev)
    mu_t = torch.as_tensor(m["w"] @ m["mu"], dtype=torch.float32, device=dev)
    in_t = torch.as_tensor(m["in_scale"], dtype=torch.float32, device=dev)
    torch.manual_seed(1000 * mc.SEED + 77)
    for net in m["nets"]:
        for q in net.parameters():
            q.requires_grad_(False)
        last = list(net.children())[-1]
        for q in last.parameters():
            q.requires_grad_(True)
        opt = torch.optim.Adam(last.parameters(), lr=FT_LR)
        for _ in range(FT_STEPS):
            hide = (torch.rand(t_y.shape, device=dev) < FT_HIDE) & ~torch.isnan(t_y)
            at_taps = (t_mu + m["out_scale"] * net(net_input(torch, t_y.masked_fill(hide, float("nan")), mu_t, in_t))) @ t_w.T
            loss = ((at_taps - torch.nan_to_num(t_y)) ** 2)[hide].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
    after = score()
    print(f"\n=== fine-tuning on {int((~check).sum())} runs; check on the {int(check.sum())} runs kept out ({n_hide} taps hidden, "
          f"{WITHHOLD_REPEATS} choices) ===\nCp RMS error at hidden taps of the kept-out runs:  before {before:.4f}  ->  after {after:.4f}")
    if after < before:
        m["finetuned"] = True
        save_model(torch, FINETUNED_PT, m["nets"], m)
        print(f"saved: {FINETUNED_PT}  (use it with  --model {FINETUNED_PT}). {MODEL_PT} is unchanged.\n"
              "NOTE: the calibration factor is still the one from XFOIL data, and the kept-out runs are of the same foils.")
    else:
        for n, s in zip(m["nets"], states):
            n.load_state_dict(s)
        print("NOT saved: fine-tuning did not lower the error on the kept-out runs.")


def cmd_selftest():
    xg = 0.5 * (1 - np.cos(np.linspace(0, np.pi, mc.NX)))
    rng = np.random.default_rng(3)
    curve = rng.standard_normal(2 * mc.NX)
    w = interpolation_matrix(np.r_[xg[7], xg[20], xg[0], xg[-1]], ["upper", "lower", "lower", "upper"], xg)
    checks = [("a tap on a stored point gets exactly the stored value (both surfaces, both ends)",
               bool(np.allclose(w @ curve, [curve[7], curve[mc.NX + 20], curve[mc.NX], curve[mc.NX - 1]], atol=1e-9)))]
    t = np.arccos(1 - 2 * xg)
    x_any = rng.uniform(0.001, 0.999, 40)
    w = interpolation_matrix(x_any, ["upper"] * 20 + ["lower"] * 20, xg)
    lin = np.r_[2 + 3 * t, -1 + 0.5 * t]
    want = np.r_[2 + 3 * np.arccos(1 - 2 * x_any[:20]), -1 + 0.5 * np.arccos(1 - 2 * x_any[20:])]
    checks.append(("between stored points the interpolation is linear in the angle, weights sum to 1, surfaces are not mixed",
                   bool(np.allclose(w @ lin, want, atol=1e-9) and np.allclose(w.sum(axis=1), 1) and not w[:20, mc.NX:].any() and not w[20:, :mc.NX].any())))
    smooth = np.r_[np.sin(3 * xg) - 1.5 * np.sqrt(xg), np.cos(2 * xg)]
    exact = np.r_[np.sin(3 * x_any[:20]) - 1.5 * np.sqrt(x_any[:20]), np.cos(2 * x_any[20:])]
    checks.append((f"a smooth curve is interpolated closely (largest error {np.abs(w @ smooth - exact).max():.4f})",
                   bool(np.abs(w @ smooth - exact).max() < 5e-3)))
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "t.csv").write_text("Tap, x_c ,Surface\nA,0.1,Upper\nB,0.5,lower\nC,0.9,upper\nD,0.3,lower\n")
        taps = read_tap_map(Path(d) / "t.csv")
        checks.append(("tap map is read (spaces and capital letters in the names of columns and surfaces are accepted)",
                       list(taps.tap) == list("ABCD") and list(taps.surface) == ["upper", "lower", "upper", "lower"]))
        (Path(d) / "u.csv").write_text("run,tap,cp,alpha_deg\nr1,A,0.1,2\nr1,B,-0.2,2\nr1,C,,2\nr2,D,0.4,5\nr2,A,x,5\nr2,B,0.3,5\n")
        y, info = read_tunnel(Path(d) / "u.csv", list(taps.tap))
        checks.append(("tunnel file: missing, empty and unreadable readings become 'no reading', nothing else is changed",
                       bool(np.allclose(y, [[0.1, -0.2, np.nan, np.nan], [np.nan, 0.3, np.nan, 0.4]], equal_nan=True) and list(info.alpha_deg) == [2, 5])))
        for name, text in (("unknown tap", "run,tap,cp\nr1,Z,0.1\n"), ("a tap twice in one run", "run,tap,cp\nr1,A,0.1\nr1,A,0.2\n")):
            (Path(d) / "v.csv").write_text(text)
            try:
                read_tunnel(Path(d) / "v.csv", list(taps.tap))
                checks.append((f"tunnel file with {name} is refused", False))
            except SystemExit:
                checks.append((f"tunnel file with {name} is refused", True))
        try:
            import torch
        except Exception as ex:
            torch = None
            print(f"  SKIP  the 3 network checks: PyTorch could not be loaded ({type(ex).__name__})")
        if torch is not None:
            dev = torch.device("cpu")
            phase = rng.uniform(0, np.pi, (5, 2))
            basis = np.array([np.r_[np.sin((j + 0.5) * np.pi * xg + phase[j, 0]), np.sin((j + 0.3) * np.pi * xg + phase[j, 1])] for j in range(5)]).T
            make = lambda n: (0.3 + rng.standard_normal((n, 5)) @ (basis * [1.0, 0.7, 0.5, 0.3, 0.2]).T).astype(np.float32)
            train, val, test = make(4000), make(500), make(500)
            mu, cov, _, _ = mc.train_statistics(train)
            tm = pd.DataFrame({"tap": [f"T{i}" for i in range(12)], "x_c": np.r_[np.linspace(0.04, 0.93, 7), np.linspace(0.08, 0.9, 5)],
                               "surface": ["upper"] * 7 + ["lower"] * 5})
            w = interpolation_matrix(tm.x_c.to_numpy(), tm.surface.to_numpy(), xg)
            kw = dict(noise=0.0, hidden=(64, 64), batch=128, patience=80)
            nets = [train_twin(torch, dev, torch.from_numpy(train), w, mu, cov, val, s, "", 80, **kw)[0] for s in (0, 1)]
            m = {"taps": list(tm.tap), "x_c": tm.x_c.to_numpy(), "surface": list(tm.surface), "w": w, "mu": mu,
                 "in_scale": np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w)) + 1e-6, "out_scale": float(np.sqrt(np.trace(cov) / len(cov))),
                 "xg": xg, "hidden": [64, 64], "train_noise": 0.0, "drop_max": DROP_MAX, "coverage": mc.COVERAGE, "torch": str(torch.__version__),
                 "finetuned": False, "calib_factor": 2.0, "calib_factor_missing": 3.0, "nets": nets}
            y = (test.astype(np.float64) @ w.T).astype(np.float32)
            full = np.sqrt(((predict(torch, dev, m, y).mean(axis=0) - test) ** 2).mean())
            y3 = y.copy()
            y3[:, [1, 6, 9]] = np.nan
            part = np.sqrt(((predict(torch, dev, m, y3).mean(axis=0) - test) ** 2).mean())
            checks.append((f"twin reconstructs the made-up curves from 12 taps at free positions (Cp RMSE {full:.3f}) and with 3 of them "
                           f"broken ({part:.3f}); spread of the data {test.std():.2f}", bool(full < 0.08 and part < 0.2)))
            save_model(torch, Path(d) / "m.pt", nets, m)
            m2 = load_model(torch, dev, Path(d) / "m.pt")
            checks.append(("a saved and re-loaded model gives exactly the same curves",
                           bool(np.array_equal(predict(torch, dev, m, y3), predict(torch, dev, m2, y3)) and m2["taps"] == m["taps"])))
            e = withheld_errors(torch, dev, m, y[:60], 3, 5)
            ok = len(e) == 60 * 3 * 5 and np.allclose(e.measured, y[e.run, e.tap]) and e.groupby("run").tap.nunique().max() <= 12
            r = lambda c: np.sqrt(((e[c] - e.measured) ** 2).mean())
            checks.append((f"withheld taps: the hidden readings are compared with the right measurements, and the twin ({r('twin'):.3f}) "
                           f"beats the mean curve ({r('mean_curve'):.3f})", bool(ok and r("twin") < r("mean_curve"))))
    print("=== SELF-TEST (digital_twin) ===")
    for text, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    if not all(ok for _, ok in checks):
        raise SystemExit("A self-test FAILED.")


def main():
    ap = argparse.ArgumentParser(description="Offline digital twin for one tunnel foil.")
    ap.add_argument("command", choices=["selftest", "template", "train", "demo", "predict", "finetune"])
    ap.add_argument("--taps", help="tap map CSV (train)")
    ap.add_argument("--data", help="tunnel CSV (predict, finetune)")
    ap.add_argument("--model", default=str(MODEL_PT), help="model file (predict, finetune)")
    ap.add_argument("--passes", type=int, default=mc.MLP_MAX_PASSES, help="upper limit of training passes (train)")
    ap.add_argument("--withhold", type=int, default=0, help="taps hidden per run in the withheld-tap validation (predict)")
    ap.add_argument("--repeats", type=int, default=WITHHOLD_REPEATS, help="different sets of hidden taps (predict)")
    a = ap.parse_args()
    if a.command == "selftest":
        cmd_selftest()
    elif a.command == "template":
        cmd_template()
    elif a.command == "train":
        if not a.taps:
            ap.error("train needs --taps FILE")
        cmd_train(a.taps, a.passes)
    elif a.command == "demo":
        cmd_demo()
    else:
        if not a.data:
            ap.error(f"{a.command} needs --data FILE")
        cmd_predict(a.data, a.model, a.withhold, a.repeats) if a.command == "predict" else cmd_finetune(a.data, a.model)


if __name__ == "__main__":
    main()