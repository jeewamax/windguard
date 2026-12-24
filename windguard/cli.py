"""python -m windguard.cli SCADA.csv --train-until 2018-07-01 --cal-until 2018-09-01 --out report"""
import argparse, json, os, numpy as np, pandas as pd
from .data import load, to_grid
from .monitor import Monitor, STATES
def main(a=None):
    p = argparse.ArgumentParser(); p.add_argument("csv"); p.add_argument("--train-until", required=True); p.add_argument("--cal-until", required=True); p.add_argument("--out", default="report")
    a = p.parse_args(a); g = to_grid(load(a.csv)); T, C = pd.Timestamp(a.train_until), pd.Timestamp(a.cal_until)
    m = Monitor().fit(g[g.index < T], g[(g.index >= T) & (g.index < C)]); new = g[g.index >= C]
    if not len(new): raise SystemExit("No data after --cal-until, so there is nothing to monitor.")
    s = m.states(new); d = m.slow_loss(new); os.makedirs(a.out, exist_ok=True)
    new.assign(expected_kW=m.expected(new), state=[STATES[k] for k in s]).to_csv(f"{a.out}/states.csv"); d.to_csv(f"{a.out}/daily_index.csv")
    r = dict(rated_kW=round(m.curve.rated, 1), rows=len(new), share={STATES[k]: round(float(np.mean(s == k)), 4) for k in range(5)},
             lost_MWh={k: round(v, 1) for k, v in m.energy_loss(new).items()}, first_slow_loss_alarm=str(d.index[d.alarm.values][0].date()) if d.alarm.any() else None)
    json.dump(r, open(f"{a.out}/summary.json", "w"), indent=1); print(json.dumps(r, indent=1))
if __name__ == "__main__": main()
