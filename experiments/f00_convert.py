"""Raw Fuhrlander files to tables. Usage: f00_convert.py fuhrlander/dataset OUT_DIR   (about 5 GB of memory per turbine)
Writes Q10.pkl (10-minute means of the average sensors, 5 turbines) and alarms.csv."""
import sys, os, re, bz2, json, numpy as np, pandas as pd
def one(src, k):
    b = bz2.open(f"{src}/turbine_{k}.json.bz2").read(); j = b.find(b'"alarms":{'); al = json.loads(b"{" + b[j:].rstrip()[:-1] + b"}")["alarms"]; b = b[:j]; D = {}
    for m in re.finditer(rb'"([^"\[\]{}:,]+)":\[([^\]]*)\]', b):
        n, v = m.group(1).decode(), m.group(2)
        if n == "date_time" or (("_avg_" in n) and b'"' not in v[:200]): D[n] = np.array(json.loads(b"[" + v + b"]")) if n == "date_time" else np.array(v.replace(b'"NA"', b"nan").replace(b"null", b"nan").split(b","), dtype="float32")
    d = pd.DataFrame(D); d["t"] = pd.to_datetime(d.pop("date_time")); return d.drop_duplicates("t").set_index("t").sort_index().resample("10min").mean(), pd.DataFrame(al)
def main(src, out):
    os.makedirs(out, exist_ok=True); Q, A = {}, []
    for k in (80, 81, 82, 83, 84): Q[k], a = one(src, k); A.append(a); print(k, Q[k].shape, len(a), flush=True)
    pd.to_pickle(Q, f"{out}/Q10.pkl"); pd.concat(A).to_csv(f"{out}/alarms.csv", index=False)
if __name__ == "__main__": main(*sys.argv[1:3])
