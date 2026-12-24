"""Load SCADA data, put it on a regular 10-minute grid, make labels and windows."""
import numpy as np, pandas as pd

ALIASES = {
    "t": ["date/time", "timestamp", "time", "datetime", "date"],
    "P": ["lv activepower (kw)", "activepower", "active power", "power (kw)", "power"],
    "V": ["wind speed (m/s)", "windspeed", "wind speed", "wind_speed"],
    "Pt": ["theoretical_power_curve (kwh)", "theoretical", "theoretical power"],
    "dir": ["wind direction (°)", "winddirection", "wind direction", "wind_direction"],
}

def load(path):
    raw = pd.read_csv(path, encoding="utf-8-sig")
    low = {c.lower().strip(): c for c in raw.columns}
    out = {}
    for key, names in ALIASES.items():
        hit = next((low[n] for n in names if n in low), None)
        if hit is None and key in ("t", "P", "V"):
            raise ValueError(f"Column for '{key}' not found. Accepted names: {names}. File has: {list(raw.columns)}")
        out[key] = raw[hit] if hit is not None else np.nan
    d = pd.DataFrame(out)
    try:
        d["t"] = pd.to_datetime(d.t, format="%d %m %Y %H:%M")
    except ValueError:
        d["t"] = pd.to_datetime(d.t)
    for c in ("P", "V", "Pt", "dir"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.drop_duplicates("t").sort_values("t").reset_index(drop=True)

def to_grid(d, freq="10min"):
    """Regular grid. Gaps stay as NaN; nothing is invented by interpolation."""
    return d.set_index("t").resample(freq).mean()

def deviation_label(g, thr=0.20):
    """The rule used in the 2026 thesis: |P - Pt| / Pt > thr. Where Pt = 0 the label is 0."""
    dev = (g.P - g.Pt).abs() / g.Pt.where(g.Pt > 0)
    y = (dev > thr).astype(float)
    y[g.P.isna()] = np.nan
    return y

def features(g):
    a = np.deg2rad(g.dir)
    return np.column_stack([g.V, g.P, np.sin(a), np.cos(a)]).astype("float32")

def windows(X, L=24):
    """Index of the LAST row of every gap-free window of length L."""
    ok = np.isfinite(X).all(1).astype(int)
    c = np.convolve(ok, np.ones(L, int))[: len(ok)]
    return np.where(c == L)[0]

def stack(X, idx, L=24):
    return np.stack([X[i - L + 1 : i + 1] for i in idx])
