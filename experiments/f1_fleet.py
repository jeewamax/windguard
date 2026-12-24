"""Experiments on the Fuhrlander wind farm (5 turbines, 2012-2014)."""
import sys, os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from windguard.fleet import *; from windguard.monitor import PowerCurve, cusum, calibrate
from sklearn.metrics import roc_auc_score
RT = 2500; OVERHEAT = [2302, 2304, 2305, 2306, 1377, 916]

def swap_test(F, H, comps, seed=0, reps=300):
    """Inject channel faults into healthy test days (2013-14, turbines 80-83) and count detections."""
    r = np.random.default_rng(seed); rows = []
    for kind in ("none", "all channels shifted by one", "5 channels mixed", "2 channels swapped", "1 channel stuck", "1 channel +10 C", "real heat: gearbox +7 C", "real heat: gearbox +15 C"):
        for _ in range(reps):
            k = int(r.choice([80, 81, 82, 83])); d = H[k]["2013":]; days = d[running(d, RT)].index.floor("D").value_counts(); t = r.choice(days[days >= 8].index.values); x = d[pd.Timestamp(t):pd.Timestamp(t) + pd.Timedelta("23h")].copy()
            x = pd.concat([d[pd.Timestamp(t) - pd.Timedelta("2D"):pd.Timestamp(t) - pd.Timedelta("1h")], x]); m = x.index >= pd.Timestamp(t); Y = x.loc[m, comps].values.copy(); n = len(comps); p = np.arange(n); ch = []
            if kind.startswith("all"): p = np.roll(p, 1)
            elif kind[0] in "52":
                ch = r.choice(n, int(kind[0]), replace=False); p[ch] = np.roll(ch, 1)
            Y = Y[:, p]; j = int(r.integers(n))
            if "stuck" in kind: Y[:, j] = Y[0, j]
            if "+10" in kind: Y[:, j] += 10
            if "gearbox" in kind: Y[:, [i for i, c in enumerate(comps) if c.startswith("Gbx") and c != "GbxWater"]] += 7 if "+7" in kind else 15
            x.loc[m, comps] = Y; z = channel_check(F.m[k], x, RT, comps)
            if pd.Timestamp(t) not in z.index: continue
            z = z.loc[pd.Timestamp(t)]; names = {a for a, b in z.which}
            rows.append(dict(kind=kind, turbine=k, flag=z.flag, any_channel=len(z.which) > 0, stuck=len(z.stuck) > 0, right=len(names & {comps[i] for i in ch}) / max(1, len(ch))))
    return pd.DataFrame(rows)

def alarm_days(AL, k, ids): 
    a = AL[(AL.turbine_id == k) & AL.alarm_id.isin(ids)]; return set(pd.to_datetime(a.date_time_ini).dt.normalize())

def overheat(F, H, AL, bad, start="2013-01-01"):
    """Can today's score tell whether the turbine's own gearbox temperature alarm will sound in the next 7 days?"""
    out = []
    for k in H:
        A = alarm_days(AL, k, OVERHEAT); d = H[k]; D = F.day[k].index; g = ["GbxB150", "GbxB151", "GbxB152", "GbxOil"]
        T = d.resample("D").mean().reindex(D); peer = pd.concat([F.peer(k, c) for c in g], axis=1).mean(axis=1); own = F.day[k][g].mean(axis=1)
        z = pd.DataFrame({"Outside temperature": T.Ta, "Bearing temperature": d.GbxB150.resample("D").max().reindex(D), "Own-history residual": own.rolling(7, min_periods=2).mean(), "Peer residual": peer.rolling(7, min_periods=2).mean()}, D)
        z["Alarm in last 7 days"] = [sum((t - pd.Timedelta(days=i)) in A for i in range(7)) for t in D]; z["y"] = [any((t + pd.Timedelta(days=i)) in A for i in range(1, 8)) for t in D]; z["quiet"] = [not any((t - pd.Timedelta(days=i)) in A for i in range(14)) for t in D]
        z["turbine"] = k; z = z[~z.index.isin(bad.get(k, []))]; out.append(z[z.index >= start])
    return pd.concat(out).dropna()

def perf(H, train, cal, test, step=("P", .05), density=True, peers=True, curves=None, horizon=21, bad={}):
    """Injected loss: same CUSUM and calibration as paper 1; statistic = own index, density corrected, or minus peers."""
    rows = []; day = {}; inj = {}
    for k, d in H.items():
        tr = d[(d.index >= train[0]) & (d.index < train[1])]; V = density_speed(tr) if density else tr.V.values; cv = PowerCurve().fit(V, tr.P.values); day[k] = perf_daily(d, cv, RT, density); inj[k] = (cv, d)
        day[k][day[k].index.isin(bad.get(k, []))] = np.nan
    for k in H:
        o = pd.DataFrame({j: day[j] for j in day if j != k}); base = o.median(axis=1).where(o.notna().sum(axis=1) >= 2) if peers else 0; s = day[k] - base
        z0 = s[(s.index >= cal[0]) & (s.index < cal[1])].dropna()
        if len(z0) < 20: continue
        mu, sd = z0.median(), max(1.4826 * (z0 - z0.median()).abs().median(), .002); h = calibrate(((z0 - mu) / sd).values, .5, .05, horizon, B=1500)
        for f in (0, .03, .05, .10):
            for t in pd.date_range(test[0], pd.Timestamp(test[1]) - pd.Timedelta(days=horizon), freq="3D"):
                q = s[(s.index >= t) & (s.index < t + pd.Timedelta(days=horizon))]
                if q.notna().sum() < 10: continue
                # a proportional loss moves the median ratio by exactly -f (1 + index); limited to partial load, as in paper 1
                v = q - f * (1 + day[k].reindex(q.index)); a = cusum(((v - mu) / sd).values, .5) > h; rows.append(dict(turbine=k, loss=f, start=t, day=int(np.argmax(a)) + 1 if a.any() else np.nan))
    return pd.DataFrame(rows), day
def boot(z, col, n=400, seed=0):
    """AUROC with a 95 % interval; whole turbine-months are resampled, because neighbouring days are not independent."""
    r = np.random.default_rng(seed); g = [x for _, x in z.groupby([z.turbine, z.index.to_period("M")])]; v = []
    for _ in range(n):
        b = pd.concat([g[i] for i in r.integers(0, len(g), len(g))])
        if 0 < b.y.sum() < len(b): v.append(roc_auc_score(b.y, b[col]))
    return roc_auc_score(z.y, z[col]), *np.quantile(v, [.025, .975])
