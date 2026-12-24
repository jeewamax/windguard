"""WindGuard monitor. Learns each turbine's own healthy power curve, then watches for
(1) stops, (2) under-production, (3) slow performance loss (daily index + CUSUM).
Only numpy/pandas are needed. The browser app implements the same algorithm in JavaScript."""
import numpy as np, pandas as pd
BIN = 0.5; NB = 60          # 0-30 m/s
STATES = ["No data", "Low wind", "Normal", "Under-producing", "Stopped"]

class PowerCurve:
    """Robust binned median curve with a robust spread per wind-speed bin."""
    def fit(self, V, P, D=None, rounds=4):
        self.sec = np.zeros(12); V0, P0 = V, P
        ok = np.isfinite(V) & np.isfinite(P) & (V >= 0) & (V < BIN * NB)
        V, P = V[ok], P[ok]
        self.rated = float(np.quantile(P, .995)); b = (V / BIN).astype(int); keep = np.ones(len(V), bool)
        # A stop is never healthy data: drop zero output in wind that normally gives power
        cut = V > 4.0; keep &= ~(cut & (P <= .005 * self.rated))
        for _ in range(rounds):
            med = np.full(NB, np.nan); s = np.full(NB, np.nan)
            for j in range(NB):
                p = P[keep & (b == j)]
                if len(p) >= 20:
                    med[j] = np.median(p); s[j] = 1.4826 * np.median(np.abs(p - med[j]))
            c = np.arange(NB) * BIN + BIN / 2; g = np.isfinite(med)
            med = np.maximum.accumulate(np.interp(c, c[g], med[g])); s = np.maximum(np.interp(c, c[g], s[g]), .005 * self.rated)
            self.c, self.med, self.s = c, med, s
            keep = (np.abs(P - self.expected(V)) <= 4 * self.spread(V)) & ~(cut & (P <= .005 * self.rated))
        self.n_healthy = int(keep.sum())
        if D is not None and np.isfinite(D).any():     # 12 direction sectors: median relative offset, shrunk towards 0
            E = np.interp(V0, self.c, self.med); top = self.med[-1]
            q = P0 / np.where(E > 0, E, np.nan) - 1; k = np.isfinite(q) & np.isfinite(D) & (E > .1 * top) & (E < .9 * top) & (np.abs(q) < .5)
            b = (np.round(np.where(k, D, 0) / 30) % 12).astype(int)
            for j in range(12):
                x = q[k & (b == j)]
                if len(x): self.sec[j] = np.median(x) * len(x) / (len(x) + 100)
        return self
    def expected(self, V, D=None):
        E = np.interp(V, self.c, self.med)
        if D is None or not self.sec.any(): return E
        d = np.where(np.isfinite(D), D, 0) % 360 / 30; i = d.astype(int) % 12; f = d - np.floor(d)
        c = np.where(np.isfinite(D), self.sec[i] * (1 - f) + self.sec[(i + 1) % 12] * f, 0)
        return np.minimum(E * (1 + c), self.med[-1])
    def spread(self, V): return np.interp(V, self.c, self.s)

class Monitor:
    def __init__(self, alpha=.01, k0=.5, false_alarm=.05, horizon=30, min_points=12, seed=0, direction=True):
        self.alpha, self.k0, self.fa, self.H, self.mp, self.seed, self.use_dir = alpha, k0, false_alarm, horizon, min_points, seed, direction
    def fit(self, train, cal):
        self.curve = PowerCurve().fit(train.V.values, train.P.values, train["dir"].values if self.use_dir else None)
        z = self._z(cal); st = self._operating(cal)
        z = z[st]; z = z[np.abs(z) < 8]
        n = len(z); self.zlo = float(np.quantile(z, max(0, self.alpha - 1 / (n + 1))))      # split-conformal lower limit
        d = self.daily(cal).dropna()
        self.mu, self.sd = float(d.median()), float(max(1.4826 * (d - d.median()).abs().median(), .002))
        self.h = calibrate(((d - self.mu) / self.sd).values, self.k0, self.fa, self.H, self.seed); return self
    def expected(self, g): return self.curve.expected(g.V.values, g["dir"].values if self.use_dir else None)
    def _z(self, g): return (g.P.values - self.expected(g)) / self.curve.spread(g.V.values)
    def _operating(self, g):
        E, r = self.expected(g), self.curve.rated
        return np.isfinite(g.P.values) & np.isfinite(g.V.values) & (E > .05 * r) & (g.P.values > .005 * r)
    def states(self, g):
        V, P = g.V.values, g.P.values; E, r = self.expected(g), self.curve.rated
        s = np.full(len(g), 2); bad = ~(np.isfinite(V) & np.isfinite(P))
        s[self._z(g) < self.zlo] = 3; s[(P <= .005 * r) & (E > .05 * r)] = 4; s[E <= .05 * r] = 1; s[bad] = 0
        return s
    def daily(self, g):
        """Daily performance index: median of P/expected - 1 in partial load, running points only."""
        V, P = g.V.values, g.P.values; E, r = self.expected(g), self.curve.rated
        u = self._operating(g) & (E > .10 * r) & (E < .90 * r) & (P > .5 * E)
        q = pd.Series(np.where(u, P / np.where(E > 0, E, np.nan) - 1, np.nan), g.index)
        x = q.resample("D"); return x.median().where(x.count() >= self.mp)
    def slow_loss(self, g):
        d = self.daily(g); z = (d - self.mu) / self.sd; S = cusum(z.values, self.k0)
        return pd.DataFrame({"index": d, "z": z, "cusum": S, "alarm": S > self.h})
    def energy_loss(self, g):
        """MWh lost in stops and under-production compared with the learned curve (10-minute rows)."""
        s = self.states(g); L = np.maximum(self.expected(g) - g.P.values, 0) / 6000
        return {STATES[k]: float(np.nansum(L[s == k])) for k in (3, 4)}

def cusum(z, k0):
    S = np.zeros(len(z)); a = 0.
    for i, x in enumerate(z):
        if np.isfinite(x): a = max(0., a - np.clip(x, -5, 5) - k0)
        S[i] = a
    return S

def calibrate(z, k0, fa, H, seed=0, B=4000, block=3):
    """Alarm limit so that a healthy H-day run raises an alarm with probability <= fa (moving-block bootstrap)."""
    r = np.random.default_rng(seed); n = len(z); M = np.empty(B)
    for b in range(B):
        st = r.integers(0, n - block + 1, H // block + 1); M[b] = cusum(np.concatenate([z[i:i + block] for i in st])[:H], k0).max()
    return float(np.quantile(M, 1 - fa))
