"""All numbers of the fleet paper except Section 3.5. Usage: f2_run.py TABLES_DIR OUT_DIR   (after f00_convert.py and f0_prepare.py)
TABLES_DIR holds Q10.pkl, H.pkl and alarms.csv. Writes f_swap.csv, f_perf.csv, f_summary.json and fig_data.pkl for figures2.py."""
import sys, os, json, pickle, warnings, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import f0_prepare as F0, f1_fleet as E; from windguard import fleet as FL
warnings.filterwarnings("ignore"); G = ["GbxB150", "GbxB151", "GbxB152", "GbxOil"]; P_, O_ = "wgdc_avg_TriGri_PwrAt", "wtrm_avg_Gbx_OilPres"
def interval(x, n=4000, L=7):
    r = np.random.default_rng(0); x = np.asarray(x); k = int(np.ceil(len(x) / L)); return [round(float(v), 2) for v in np.quantile([np.mean(np.concatenate([x[i:i + L] for i in r.integers(0, len(x) - L + 1, k)])[:len(x)]) for _ in range(n)], [.025, .975])]
def level(H, comps, bad, until="2013-01-01"):
    """Error against a model learned on the other four turbines."""
    X = {k: FL.features(d, E.RT) for k, d in H.items()}; on = {k: FL.running(d, E.RT) & ~d.index.floor("D").isin(bad[k]) for k, d in H.items()}; out = {}
    for k in H:
        J = [j for j in H if j != k]; r = {}
        for c in comps: a = {j: on[j] & (H[j].index < until) for j in J}; m = FL.ThermalModel().fit(np.vstack([X[j][a[j]] for j in J]), np.concatenate([FL.valid(H[j][c].values)[a[j]] for j in J])); r[c] = np.where(on[k], FL.valid(H[k][c].values) - m.predict(X[k]), np.nan)
        out[k] = pd.DataFrame(r, H[k].index)
    return out
def main(src, out):
    os.makedirs(out, exist_ok=True); Q = pd.read_pickle(f"{src}/Q10.pkl"); H = {k: d["2012-01-01":"2014-12-08"] for k, d in pd.read_pickle(f"{src}/H.pkl").items()}; AL = pd.read_csv(f"{src}/alarms.csv"); C = list(F0.C); S = {}
    F = FL.Fleet(H, E.RT, C, ("2012-01-01", "2013-01-01")).fit(); CK = {k: FL.channel_check(F.m[k], H[k], E.RT, C) for k in H}
    bad = {k: [t for t in z.index[z.flag] if any(abs((t - u).days) in (1, 2, 3) for u in z.index[z.flag])] for k, z in CK.items()}; S["confirmed days"] = {k: [str(t)[:10] for t in v] for k, v in bad.items()}; S["days flagged on 80-83"] = int(sum(CK[k].flag.sum() for k in (80, 81, 82, 83))); S["days checked on 80-83"] = sum(len(CK[k]) for k in (80, 81, 82, 83))
    sw = E.swap_test(F, H, C, reps=500); sw.to_csv(f"{out}/f_swap.csv", index=False); S["simulated faults"] = sw.groupby("kind")[["flag", "stuck"]].mean().round(3).to_dict("index")
    o = E.overheat(F, H, AL, bad); S["alarm days, AUROC"] = dict(n=len(o), positive=int(o.y.sum()), **{c: [round(float(v), 2) for v in E.boot(o, c)] for c in ("Outside temperature", "Bearing temperature", "Own-history residual", "Peer residual")})
    L = level(H, G, bad); d = {k: L[k].mean(axis=1).resample("D").median().dropna() for k in H}; a, b = d[81]["2014-04-10":"2014-08-07"], d[81]["2014-08-09":"2014-12-08"]; S["turbine 81 before and after service"] = [round(a.mean(), 2), interval(a), round(b.mean(), 2), interval(b)]
    x = pd.DataFrame({c: F.peer(84, c) for c in G}).mean(axis=1); x = x[~x.index.isin(bad[84])]["2014-04-27":"2014-05-29"].dropna(); S["turbine 84 before the mix-up"] = [round(x.mean(), 2), interval(x)]; nv = F.day[84][G].abs().max(axis=1)["2014-05-17":"2014-06-06"].dropna(); S["turbine 84 error 29 and 30 May"] = [round(float(nv[t]), 1) for t in ("2014-05-29", "2014-05-30")]
    R = []; per = {"Sep-Dec 2012": (("2012-01-01", "2012-07-01"), ("2012-07-01", "2012-09-01"), ("2012-09-01", "2012-12-31")), "Mar-Dec 2014": (("2012-01-01", "2013-01-01"), ("2013-12-10", "2014-03-15"), ("2014-03-15", "2014-12-08"))}
    for n, t in per.items():
        for m, den, pe in (("Own curve", False, False), ("+ air density", True, False), ("+ neighbours", True, True)): r, _ = E.perf(H, *t, density=den, peers=pe, bad=bad); R.append(r.assign(period=n, method=m))
    R = pd.concat(R); R.to_csv(f"{out}/f_perf.csv", index=False); W = R.groupby(["period", "method", "loss"], sort=False).day.apply(lambda v: v.notna().mean()).unstack(); S["runs with an alarm"] = {" ".join(i): v.round(3).tolist() for i, v in W.iterrows()}
    pr = {k: Q[k][O_][Q[k][P_] > 500].resample("D").median().rolling(14, min_periods=4).median().reindex(pd.date_range("2012-01-01", "2014-12-08")) for k in (80, 81, 82, 83)}
    pickle.dump(dict(raw84=H[84]["2014-05-17":"2014-06-09"], naive84=nv, share={k: z.share for k, z in CK.items()}, bad=bad, level={k: FL.daily(L[k].mean(axis=1).values, L[k].index).rolling(14, min_periods=4).median() for k in H}, press=pr, al81=sorted(E.alarm_days(AL, 81, E.OVERHEAT)), perf=W.loc["Mar-Dec 2014"]), open(f"{out}/fig_data.pkl", "wb"))
    json.dump(S, open(f"{out}/f_summary.json", "w"), indent=1); print(json.dumps(S, indent=1))
if __name__ == "__main__": main(*sys.argv[1:3])
