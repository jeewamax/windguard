"""Neighbour comparison on real monthly production of Danish turbines, January 2023 to September 2026.
Data: Danish Energy Agency (Energistyrelsen), as compiled in github.com/tbuhl/DK_Live_windmap (folder data/).
Usage: g1_denmark_2026.py DK_Live_windmap/data OUT_DIR
Values are capacity factors in steps of 0.4 percentage points. A zero can mean a stopped turbine or a missing report."""
import sys, os, json, numpy as np, pandas as pd
from scipy.spatial import cKDTree

def load(folder):
    h, t = (json.load(open(f"{folder}/{f}.json")) for f in ("history", "turbines")); n = t["n"]
    raw = np.fromfile(f"{folder}/history.bin", np.uint8).reshape(h["nAnnual"] + h["nMonthly"], n)[h["nAnnual"]:]
    m = pd.period_range(h["monthStart"], periods=h["nMonthly"], freq="M"); s = m.get_loc(pd.Period("2023-01", "M"))
    P = pd.DataFrame({k: t[k] for k in ("lon", "lat", "cap", "off", "con", "dec", "park")}); X = np.where(raw == 255, np.nan, raw / 250.)[s:]; m = m[s:]
    ok = (P.dec.isna() & (P.con < 2022 * 12) & (P.cap >= 500) & (P.park < 0) & (P.off == 0)).values & np.isfinite(X).all(0) & ((X[:36] > .02).sum(0) >= 33)
    P, X = P[ok].reset_index(drop=True), X[:, ok]; xy = np.c_[P.lon * 111.32 * np.cos(np.radians(56)), P.lat * 111.32]; d, j = cKDTree(xy).query(xy, k=11); near = d[:, 10] < 20
    return m, P[near].reset_index(drop=True), X[:, near], np.median(X[:, j[near][:, 1:]], axis=2), xy[near], d[near, 10]

def neighbours(Y, N, tr, te):
    """Robust line per turbine: own output against the median of its 10 nearest turbines in the same month."""
    A, B = N[tr], Y[tr]; w = np.ones_like(A)
    for _ in range(8):
        s = w.sum(0); mx, my = (w * A).sum(0) / s, (w * B).sum(0) / s; b = (w * (A - mx) * (B - my)).sum(0) / (w * (A - mx) ** 2).sum(0); a = my - b * mx
        r = B - a - b * A; q = 1.4826 * np.median(abs(r - np.median(r, 0)), 0) + .004; w = np.clip(1 - (r / (4.7 * q)) ** 2, 1e-3, 1) ** 2
    return np.clip(a + b * N[te], .01, None)

def own_past(Y, m, tr, te):
    """Median of the same calendar month in the learning years."""
    mo = np.array([x.month for x in m]); return np.array([np.median(Y[[k for k in tr if mo[k] == mo[q]]], 0) for q in te])

def worst3(O, E, hours): return np.array([(O[i:i + 3] * hours[i:i + 3]).sum(0) / (E[i:i + 3] * hours[i:i + 3]).sum(0) for i in range(len(O) - 2)]).min(0)

def main(folder, out):
    os.makedirs(out, exist_ok=True); m, P, Y, N, xy, d = load(folder); hr = np.array([x.days_in_month * 24 for x in m])[:, None]; R = range
    y25, y26 = list(R(24, 33)), list(R(36, 45)); E = {"Neighbours": (neighbours(Y, N, list(R(24)), y25), neighbours(Y, N, list(R(36)), y26)), "Own past": (own_past(Y, m, list(R(24)), y25), own_past(Y, m, list(R(36)), y26))}
    print(f"{len(P)} turbines, {P.cap.sum() / 1e3:.0f} MW, {m[0]} to {m[-1]}, median distance to 10th neighbour {np.median(d):.1f} km")
    cell = (np.floor(xy / 25) @ np.array([1000, 1])).astype(int); G = [np.where(cell == c)[0] for c in np.unique(cell)]; rng = np.random.default_rng(1); err, rows = [], []
    for name, (e25, e26) in E.items():
        a = 100 * abs(Y[y26] - e26) / e26; bs = [np.median(a[:, np.concatenate([G[k] for k in rng.integers(0, len(G), len(G))])]) for _ in R(1000)]
        err.append(dict(method=name, median_error_2025=100 * np.median(abs(Y[y25] - e25) / e25), median_error_2026=np.median(a), low=np.percentile(bs, 2.5), high=np.percentile(bs, 97.5)))
        w25, w26 = worst3(Y[y25], e25, hr[y25]), worst3(Y[y26], e26, hr[y26]); cal = np.quantile(w25, .1)
        for rule, lim in (("fixed 0.80", .8), ("10% of turbines in 2025", cal)):
            r = dict(method=name, rule=rule, limit=lim, flagged_2025=np.mean(w25 < lim), flagged_2026=np.mean(w26 < lim))
            for loss in (.1, .2, .3, .5): Z = Y[y26].copy(); Z[3:] *= 1 - loss; r[f"found_{int(100 * loss)}"] = np.mean((worst3(Z, e26, hr[y26]) < lim)[w26 >= lim])
            rows.append(r)
        if name == "Neighbours":
            tot = {y: (Y[i] * hr[i]).sum(0) / (e * hr[i]).sum(0) for y, i, e in ((2025, y25, e25), (2026, y26, e26))}; gap = ((e26 - Y[y26]) * hr[y26] * P.cap.values / 1e6).sum(0)
            print({y: {q: (int((v < q).sum()), round(float((v < q).mean()), 3)) for q in (.9, .75)} for y, v in tot.items()}, "missing GWh in turbines below 0.9:", round(gap[tot[2026] < .9].sum()), "expected, all:", round((e26 * hr[y26] * P.cap.values / 1e6).sum()), "| of those with a zero month:", int(((Y[y26] == 0).any(0) & (tot[2026] < .9)).sum()))
    err, rows = pd.DataFrame(err), pd.DataFrame(rows); print(err.round(2).to_string()); print(rows.round(3).to_string()); err.round(3).to_csv(f"{out}/g_error.csv", index=False); rows.round(4).to_csv(f"{out}/g_alarm.csv", index=False)
    pd.DataFrame({"month": [str(m[i]) for i in y26], **{k: 100 * np.median(abs(Y[y26] - v[1]) / v[1], 1) for k, v in E.items()}}).round(2).to_csv(f"{out}/g_month.csv", index=False)
    return dict(m=m, P=P, Y=Y, E=E, y26=y26, err=err, rows=rows)
if __name__ == "__main__": main(*sys.argv[1:3])
