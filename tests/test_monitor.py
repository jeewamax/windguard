import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from windguard.monitor import *; from windguard.data import *
def farm(days, seed=0, loss=0., start="2020-01-01"):
    r = np.random.default_rng(seed); n = days * 144; V = np.clip(8 + 3 * np.sin(np.arange(n) / 200) + r.normal(0, 1.2, n), 0, 24)
    P = 2000 * np.clip((V - 3) / 9, 0, 1) ** 2 * (1 - loss) + r.normal(0, 15, n); return pd.DataFrame({"V": V, "P": np.maximum(P, 0), "dir": 180.}, pd.date_range(start, periods=n, freq="10min"))
def fitted(): return Monitor(horizon=30).fit(farm(60), farm(40, 1))
def test_curve_is_monotone_and_close():
    c = fitted().curve; assert (np.diff(c.med) >= 0).all(); assert abs(c.expected(np.array([9.]))[0] - 2000 * (6 / 9) ** 2) < 40
def test_stop_and_underproduction_states():
    m = fitted(); g = farm(1, 2); g["V"] = 10.; g["P"] = 2000 * (7 / 9) ** 2; g.iloc[0, 1] = 0; g.iloc[1, 1] = 500; g.iloc[2, 0] = np.nan; s = m.states(g); assert list(s[:4]) == [4, 3, 0, 2]
def test_loss_is_found_and_healthy_is_quiet():
    m = fitted(); assert m.slow_loss(farm(30, 3, .10)).alarm.any(); assert not m.slow_loss(farm(30, 4)).alarm.any()
def test_gap_is_not_filled_and_windows_skip_it():
    d = pd.DataFrame({"t": pd.date_range("2020-01-01", periods=60, freq="10min"), "P": 1., "V": 5., "Pt": 1., "dir": 0.}).drop(range(30, 33)); g = to_grid(d)
    assert g.P.isna().sum() == 3; w = windows(features(g), 24); assert set(w) == set(range(23, 30)) | set(range(56, 60))
