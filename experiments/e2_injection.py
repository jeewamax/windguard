"""E2: detection of injected (simulated) faults with known start time. Every detector uses the same CUSUM and the same
false-alarm calibration, so only the daily statistic differs."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from windguard.data import *; from windguard.monitor import *
from sklearn.ensemble import HistGradientBoostingRegressor
FOLDS = {"A": ("2018-01-01", "2018-05-01", "2018-07-01", "2018-09-01"), "B": ("2018-01-01", "2018-07-01", "2018-09-01", "2018-11-01"), "C": ("2018-01-01", "2018-09-01", "2018-11-01", "2019-01-01")}
FAULTS = {"Power loss 3%": ("P", .03, 0), "Power loss 5%": ("P", .05, 0), "Power loss 10%": ("P", .10, 0), "Power loss 20%": ("P", .20, 0),
          "Slow loss to 10% in 14 d": ("P", .10, 14), "Wind sensor reads 5% high": ("V", .05, 0)}
def cut(g, a, b): return g[(g.index >= a) & (g.index < b)]
def inject(g, start, fault, E, rated):
    ch, f, ramp = fault; x = g.copy(); days = (x.index - start).total_seconds().values / 86400
    w = np.where(days < 0, 0, f if ramp == 0 else f * np.clip(days / max(ramp, 1e-9), 0, 1))
    if ch == "P":    # aerodynamic loss: partial load only, pitch control hides it at rated power
        x["P"] = np.where((E < .95 * rated) & (x.P > 0), x.P * (1 - w), x.P)
    else: x["V"] = x.V * (1 + w)
    return x
def main(path, out, e1=None, horizon=21):
    g = to_grid(load(path)); rows = []; info = []
    for fold, (a, b, c, e) in FOLDS.items():
        tr, ca, te = cut(g, a, b), cut(g, b, c), cut(g, c, e); mon = Monitor(horizon=horizon).fit(tr, ca); plain = Monitor(horizon=horizon, direction=False).fit(tr, ca); cv = plain.curve
        E0 = cv.expected(tr.V.values); ok = (np.abs(tr.P - E0) <= 4 * cv.spread(tr.V.values)).values
        gb = HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=.05, random_state=0)
        fx = lambda q: np.column_stack([q.V, np.sin(np.deg2rad(q.dir)), np.cos(np.deg2rad(q.dir))]); gb.fit(fx(tr)[ok], tr.P[ok])
        def d_gb(q):
            Q = pd.Series(np.nan, q.index); m = q.V.notna() & q.P.notna(); E = np.zeros(len(q)); E[m] = gb.predict(fx(q[m]))
            u = m & (E > .1 * cv.rated) & (E < .9 * cv.rated) & (q.P > .5 * E); Q[u] = q.P[u] / E[u] - 1
            r = Q.resample("D"); return r.median().where(r.count() >= 12)
        def d_rule(q):   # Pt is the manufacturer's curve read at the measured wind speed
            pt = pd.Series(np.interp(q.V, pcx, pcy), q.index).where(q.V.notna()); u = (pt > 0) & q.P.notna()
            f = ((q.P - pt).abs() / pt > .2).where(u).astype(float); r = f.resample("D"); return -r.mean().where(r.count() >= 12)
        cc = g.dropna().sort_values("V"); pcx, pcy = cc.V.values, cc.Pt.values
        det = {"WindGuard": mon.daily, "WindGuard, no direction": plain.daily, "Gradient-boosting curve": d_gb, "20% rule (thesis)": d_rule}
        if e1 and fold == "C":
            import tensorflow as tf; from windguard.nets import build
            X = features(g); base = g.index < "2018-09-01"; mu, sd = np.nanmean(X[base], 0), np.nanstd(X[base], 0)
            for s in range(5):
                net, _ = build("CNN-LSTM-Att", seed=s); net.load_weights(f"{e1}/hybrid_{s}.weights.h5")
                def d_net(q, net=net):
                    Z = (features(q) - mu) / sd; ix = windows(Z); p = net.predict(stack(Z, ix), batch_size=4096, verbose=0)[:, 0]
                    r = pd.Series(p, q.index[ix]).resample("D"); return -r.mean().where(r.count() >= 12).reindex(pd.date_range(q.index[0], q.index[-1], freq="D"))
                det[f"CNN-LSTM-Att seed {s}"] = d_net
        starts = pd.date_range(c, pd.Timestamp(e) - pd.Timedelta(days=horizon), freq="2D")
        for name, fn in det.items():
            z0 = fn(ca).dropna(); mu0 = z0.median(); sd0 = max(1.4826 * (z0 - mu0).abs().median(), .002)
            h = calibrate(((z0 - mu0) / sd0).values, .5, .05, horizon); info.append(dict(fold=fold, detector=name, mu=mu0, sd=sd0, h=h, cal_days=len(z0)))
            def run(q):
                S = cusum(((fn(q) - mu0) / sd0).values, .5) > h; return int(np.argmax(S)) + 1 if S.any() else np.nan
            for s in starts:
                seg = te[(te.index >= s) & (te.index < s + pd.Timedelta(days=horizon))]; E = cv.expected(seg.V.values)
                rows.append(dict(fold=fold, detector=name, fault="None (healthy)", start=s, day=run(seg)))
                for k, f in FAULTS.items(): rows.append(dict(fold=fold, detector=name, fault=k, start=s, day=run(inject(seg, s, f, E, cv.rated))))
            print(fold, name, flush=True)
    os.makedirs(out, exist_ok=True); pd.DataFrame(rows).to_csv(f"{out}/e2_runs.csv", index=False); pd.DataFrame(info).to_csv(f"{out}/e2_info.csv", index=False)
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
