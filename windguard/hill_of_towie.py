"""Turn the open Hill of Towie data (RES, CC BY 4.0, https://zenodo.org/records/25017004) into WindGuard fleet files.

    python -m windguard.hill_of_towie 2025.zip 2026.zip --out hot_2026

Writes one hourly CSV per turbine (T01.csv to T21.csv) for the web app and app/watch.js.
Times in the source are UTC and mark the END of each 10 minutes, so 10 minutes are taken off before the hour is formed.
Every mean temperature in table tblSCTurTemp is kept under its own name, because this program does not guess what a sensor is.
"""
import argparse, os, re, zipfile, pandas as pd
WANT = {"tblSCTurGrid": {"wtc_ActPower_mean": "power_kW"}, "tblSCTurbine": {"wtc_AcWindSp_mean": "wind_speed"}, "tblSCTurTemp": {"wtc_AmbieTmp_mean": "outside_temp"}}
FIRST = 2304510  # station number of turbine T01

def table(zips, name, turbines=None):
    parts = []
    for path in zips:
        with zipfile.ZipFile(path) as z:
            for f in sorted(n for n in z.namelist() if re.fullmatch(name + r"_\d{4}_\d{2}\.csv", os.path.basename(n))):
                head = list(pd.read_csv(z.open(f), nrows=0).columns); fixed = WANT[name]
                miss = [c for c in ("TimeStamp", "StationId", *fixed) if c not in head]
                if miss: raise SystemExit(f"{f} in {path} has no column {', '.join(miss)}")
                extra = {c: re.sub(r"^wtc_|_mean$", "", c) + "_tmp" for c in head if name == "tblSCTurTemp" and c.endswith("_mean") and c not in fixed}
                d = pd.read_csv(z.open(f), usecols=["TimeStamp", "StationId", *fixed, *extra]).rename(columns={**fixed, **extra})
                if turbines: d = d[d.StationId.isin(turbines)]
                d["time"] = (pd.to_datetime(d.pop("TimeStamp")) - pd.Timedelta("10min")).dt.floor("h")
                parts.append(d.drop_duplicates(["StationId", "time", *[c for c in d if c not in ("StationId", "time")]]).groupby(["StationId", "time"]).mean())
    if not parts: raise SystemExit(f"No {name} table in {', '.join(zips)}. Use the full year files, for example 2026.zip.")
    return pd.concat(parts).groupby(level=[0, 1]).mean()

def convert(zips, out, turbines=None):
    ids = [FIRST + t - 1 for t in turbines] if turbines else None
    D = pd.concat([table(zips, n, ids) for n in WANT], axis=1); D = D[D.power_kW.notna()]; os.makedirs(out, exist_ok=True); made = []
    for s, d in D.groupby(level=0):
        p = os.path.join(out, f"T{s - FIRST + 1:02d}.csv"); d = d.droplevel(0); d.index = d.index.strftime("%Y-%m-%d %H:%M"); d.round(2).to_csv(p, index_label="time"); made.append((p, len(d)))
    return made

def main(a=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("zips", nargs="+"); p.add_argument("--out", default="hill_of_towie"); p.add_argument("--turbines", type=int, nargs="*")
    a = p.parse_args(a)
    for f, n in convert(a.zips, a.out, a.turbines): print(f, n, "hours")
if __name__ == "__main__": main()
