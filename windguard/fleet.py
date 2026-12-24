"""WindGuard 2: many sensors, many turbines. Hourly data.
Input per turbine: DataFrame on an hourly index with P (kW), V (m/s), Ta (outside temperature, C) and any component temperatures.
 1. ThermalModel  - expected temperature of a component from load and outside temperature (ridge regression with heat memory)
 2. peer residual - the same residual minus the median of the other turbines, which removes weather and season
 3. ChannelCheck  - does each channel still behave like the sensor in its name? Finds swapped, stuck and impossible channels
 4. performance   - air-density corrected power curve, compared with the peers
"""
import numpy as np, pandas as pd
from .monitor import PowerCurve, cusum, calibrate

def ewm(x, hl):  # gap-tolerant exponential memory, half-life in hours
    a = .5 ** (1 / hl); v = np.asarray(x, float); o = np.empty(len(v)); s = np.nan
    for i, q in enumerate(v):
        if np.isfinite(q): s = q if not np.isfinite(s) else a * s + (1 - a) * q
        o[i] = s
    return o

def features(d, rated):
    p = np.clip(d.P.values / rated, 0, 1.2); A = d.Ta.values / 10; p1, p6 = ewm(p, 1), ewm(p, 6)
    return np.column_stack([A, ewm(A, 6), p, p1, p6, p * p, p1 * p1, p1 * A])

def running(d, rated):
    r = np.nan_to_num(d.P.values, nan=0) > .04 * rated; return r & np.r_[False, r[:-1]]

class ThermalModel:
    """Ridge regression, fitted twice: the second time without points further than 4 robust standard deviations."""
    def fit(self, X, y, lam=1.):
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        for _ in range(2):
            Z = X[ok]; self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-9; Z = (Z - self.mu) / self.sd; self.b0 = y[ok].mean()
            self.b = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y[ok] - self.b0)); e = y - self.predict(X)
            self.s = 1.4826 * np.nanmedian(np.abs(e[ok] - np.nanmedian(e[ok]))); ok = ok & (np.abs(e) < 4 * self.s)
        self.n = int(ok.sum()); return self
    def predict(self, X): return self.b0 + ((X - self.mu) / self.sd) @ self.b

def valid(y): return np.where((y > 1) & (y < 150), y, np.nan)
def daily(x, idx, n=4):
    r = pd.Series(x, idx).resample("D"); return r.median().where(r.count() >= n)

class Fleet:
    def __init__(self, data, rated, comps, train): self.data, self.rated, self.comps, self.train = data, rated, comps, train
    def fit(self):
        self.m, self.res = {}, {}
        for k, d in self.data.items():
            X = features(d, self.rated); on = running(d, self.rated); tr = on & (d.index >= self.train[0]) & (d.index < self.train[1]); self.m[k] = {}; r = {}
            for c in self.comps:
                y = np.where(on, valid(d[c].values), np.nan)
                if np.isfinite(y[tr]).sum() < 500: continue
                m = ThermalModel().fit(X[tr], y[tr]); self.m[k][c] = m; r[c] = y - m.predict(X)
            self.res[k] = pd.DataFrame(r, d.index)
        self.day = {k: r.apply(lambda s: daily(s.values, r.index)) for k, r in self.res.items()}; return self
    def peer(self, k, c, day=None):
        """Daily residual minus the median of at least two other turbines."""
        D = day or self.day; o = pd.DataFrame({j: D[j][c] for j in D if j != k and c in D[j]}); return D[k][c] - o.median(axis=1).where(o.notna().sum(axis=1) >= 2)

def channel_check(models, d, rated, comps, days=1, ratio=.5, gap=4., share=.3):
    """Daily identity test. A channel is suspicious when its own model misses by more than `gap` C (mean over the running hours) and
    another component's model explains it at least twice as well (`ratio`). The turbine is flagged when at least `share` of its channels are, and at least two read too high
    and two too low. Real overheating only reads too high, so it is never explained away as a sensor fault."""
    X = features(d, rated); on = running(d, rated); names = [c for c in comps if c in models]; E = np.column_stack([models[c].predict(X) for c in names]); Y = np.column_stack([np.where(on, d[c].values, np.nan) for c in names])
    day = d.index.floor("D"); out = []
    for t, ix in pd.Series(range(len(d))).groupby(day).indices.items():
        ix = ix[on[ix]]
        if len(ix) < 4: continue
        y, e = Y[ix], E[ix]; err = np.nanmean(np.abs(y[:, :, None] - e[:, None, :]), 0)          # rows: channel, columns: model
        own = np.diag(err); oth = err + np.diag(np.full(len(names), np.inf)); j = oth.argmin(1); bad = (own > gap) & (oth.min(1) < ratio * own)
        imp = ((y < -30) | (y > 150)).mean(0) > .5; stuck = (np.nanstd(y, 0) < .02) & (np.nanstd(d.P.values[ix]) > .05 * rated)
        sign = np.nanmean(y - np.stack([e[:, i] for i in range(len(names))], 1), 0); both = (bad & (sign > 0)).sum() >= 2 and (bad & (sign < 0)).sum() >= 2
        out.append(dict(day=t, swapped=int(bad.sum()), share=float(bad.mean()), flag=bool(bad.mean() >= share and both), which=[(names[a], names[j[a]]) for a in np.where(bad)[0]], impossible=[names[a] for a in np.where(imp)[0]], stuck=[names[a] for a in np.where(stuck)[0]]))
    return pd.DataFrame(out).set_index("day")

def density_speed(d): return d.V.values * (288.15 / (273.15 + d.Ta.values)) ** (1 / 3)   # constant pressure cancels in the learned curve
def perf_daily(d, curve, rated, density=True):
    V = density_speed(d) if density else d.V.values; E = curve.expected(V); P = d.P.values
    u = np.isfinite(P) & np.isfinite(V) & (P > .02 * rated) & (E > .10 * rated) & (E < .90 * rated) & (P > .5 * E)
    return daily(np.where(u, P / np.where(E > 0, E, np.nan) - 1, np.nan), d.index)
