/* WindGuard engine: the same algorithm as windguard/monitor.py, in plain JavaScript.
   Data: {t: Float64Array ms (regular 10-min grid), V, P, D: Float64Array with NaN for gaps} */
const WG = (() => {
  const BIN = 0.5, NB = 60, STEP = 6e5, STATES = ["No data", "Low wind", "Normal", "Under-producing", "Stopped"];
  const fin = Number.isFinite;
  const quant = (a, q) => { const s = Float64Array.from(a).sort(), i = (s.length - 1) * q, l = Math.floor(i); return s[l] + (s[Math.min(l + 1, s.length - 1)] - s[l]) * (i - l); };
  const med = a => quant(a, .5);
  const interp = (x, X, Y) => { const n = X.length; if (!fin(x)) return NaN; if (x <= X[0]) return Y[0]; if (x >= X[n - 1]) return Y[n - 1];
    let l = 0, h = n - 1; while (h - l > 1) { const m = (l + h) >> 1; X[m] <= x ? l = m : h = m; } return Y[l] + (Y[h] - Y[l]) * (x - X[l]) / (X[h] - X[l]); };
  const pyRound = x => { const f = Math.floor(x), d = x - f; return d > .5 || (d === .5 && f % 2) ? f + 1 : f; };

  function parse(text) {
    const lines = text.replace(/^\ufeff/, "").split(/\r?\n/).filter(l => l.trim()); if (lines.length < 2) throw Error("The file is empty.");
    const sep = [";", "\t", ","].find(s => lines[0].split(s).length > 2) || ",";
    const head = lines[0].split(sep).map(h => h.replace(/"/g, "").trim().toLowerCase()); const col = re => head.findIndex(h => re.test(h));
    const it = col(/date|time/), iv = col(/wind.?speed|^v$|^ws$/), ip = head.findIndex(h => /power|^p$/.test(h) && !/theor|react/.test(h)), id = col(/dir/);
    const miss = [[it, "date/time"], [iv, "wind speed"], [ip, "active power"]].filter(x => x[0] < 0).map(x => x[1]);
    if (miss.length) throw Error("Column not found: " + miss.join(", ") + ". The file has: " + head.join(", "));
    const num = s => { s = (s || "").replace(/"/g, "").trim(); if (sep === ";") s = s.replace(",", "."); return s === "" ? NaN : +s; };
    const time = s => { s = (s || "").replace(/"/g, "").trim(); let m;
      if (/^\d{7,8}$/.test(s)) return +s * 6e5;                                             // compact demo file: 10-minute index
      if (m = s.match(/^(\d{4})[-\/](\d\d?)[-\/](\d\d?)[ T]?(\d\d?)?:?(\d\d)?/)) return Date.UTC(m[1], m[2] - 1, m[3], m[4] || 0, m[5] || 0);
      if (m = s.match(/^(\d\d?)[ .\/-](\d\d?)[ .\/-](\d{4}) +(\d\d?):(\d\d)/)) return Date.UTC(m[3], m[2] - 1, m[1], m[4], m[5]); return NaN; };
    const R = []; let bad = 0;
    for (let i = 1; i < lines.length; i++) { const c = lines[i].split(sep), t = time(c[it]); fin(t) ? R.push([Math.floor(t / STEP), num(c[iv]), num(c[ip]), id < 0 ? NaN : num(c[id])]) : bad++; }
    if (!R.length) throw Error("No date could be read. Use 2018-01-31 14:20 or 31 01 2018 14:20 (day first).");
    let a = Infinity, b = -Infinity; for (const r of R) { a = Math.min(a, r[0]); b = Math.max(b, r[0]); }
    if (b - a > 3e6) throw Error("The dates cover more than 50 years. Please check the date column.");
    const n = b - a + 1, g = { t: new Float64Array(n), V: new Float64Array(n).fill(NaN), P: new Float64Array(n).fill(NaN), D: new Float64Array(n).fill(NaN), bad, rows: R.length };
    for (let i = 0; i < n; i++) g.t[i] = (a + i) * STEP; for (const r of R) { const i = r[0] - a; g.V[i] = r[1]; g.P[i] = r[2]; g.D[i] = r[3]; } return g;
  }
  const slice = (g, a, b) => { const o = {}; for (const k of ["t", "V", "P", "D"]) { let i = 0, j = g.t.length; while (i < j && g.t[i] < a) i++; while (j > i && g.t[j - 1] >= b) j--; o[k] = g[k].slice(i, j); } return o; };

  function fitCurve(g) {
    const ok = []; for (let i = 0; i < g.V.length; i++) if (fin(g.V[i]) && fin(g.P[i]) && g.V[i] >= 0 && g.V[i] < BIN * NB) ok.push(i);
    if (ok.length < 2000) throw Error("At least two weeks of data with power and wind speed are needed for learning.");
    const V = ok.map(i => g.V[i]), P = ok.map(i => g.P[i]), rated = quant(P, .995), stop = V.map((v, i) => v > 4 && P[i] <= .005 * rated);
    let keep = stop.map(s => !s); const C = Array.from({ length: NB }, (_, j) => j * BIN + BIN / 2); let c = { rated, C, sec: new Array(12).fill(0) };
    for (let r = 0; r < 4; r++) {
      const B = Array.from({ length: NB }, () => []); V.forEach((v, i) => keep[i] && B[Math.floor(v / BIN)].push(P[i]));
      const X = [], M = [], S = []; B.forEach((p, j) => { if (p.length >= 20) { const m = med(p); X.push(C[j]); M.push(m); S.push(1.4826 * med(p.map(x => Math.abs(x - m)))); } });
      if (X.length < 5) throw Error("Too little variety in wind speed to learn a power curve.");
      let top = -Infinity; c.med = C.map(x => top = Math.max(top, interp(x, X, M))); c.s = C.map(x => Math.max(interp(x, X, S), .005 * rated));
      keep = V.map((v, i) => Math.abs(P[i] - interp(v, C, c.med)) <= 4 * interp(v, C, c.s) && !stop[i]);
    }
    c.healthy = keep.filter(Boolean).length; const top = c.med[NB - 1], Q = Array.from({ length: 12 }, () => []);
    for (let i = 0; i < g.V.length; i++) { const E = interp(g.V[i], C, c.med), q = g.P[i] / E - 1; if (fin(q) && fin(g.D[i]) && E > .1 * top && E < .9 * top && Math.abs(q) < .5) Q[((pyRound(g.D[i] / 30) % 12) + 12) % 12].push(q); }
    c.sec = Q.map(x => x.length ? med(x) * x.length / (x.length + 100) : 0); return c;
  }
  function expected(c, g) { const top = c.med[NB - 1], o = new Float64Array(g.V.length);
    for (let i = 0; i < o.length; i++) { const E = interp(g.V[i], c.C, c.med); let k = 0; if (fin(g.D[i])) { const d = ((g.D[i] % 360) + 360) % 360 / 30, a = Math.floor(d), f = d - a; k = c.sec[a % 12] * (1 - f) + c.sec[(a + 1) % 12] * f; } o[i] = c.sec.some(x => x) ? Math.min(E * (1 + k), top) : E; } return o; }
  const zs = (c, g, E) => E.map((e, i) => (g.P[i] - e) / interp(g.V[i], c.C, c.s));

  function daily(c, g, E = expected(c, g)) {
    const r = c.rated, M = new Map(); for (let i = 0; i < E.length; i++) { const d = Math.floor(g.t[i] / 864e5); if (!M.has(d)) M.set(d, []);
      if (fin(E[i]) && fin(g.P[i]) && g.P[i] > .005 * r && E[i] > .1 * r && E[i] < .9 * r && g.P[i] > .5 * E[i]) M.get(d).push(g.P[i] / E[i] - 1); }
    return [...M].map(([d, x]) => ({ t: d * 864e5, v: x.length >= 12 ? med(x) : NaN }));
  }
  const cusum = (z, k0) => { let a = 0; return z.map(x => { if (fin(x)) a = Math.max(0, a - Math.max(-5, Math.min(5, x)) - k0); return a; }); };
  function calibrate(z, k0, fa, H, B = 4000, block = 3) {
    let s = 12345; const rnd = () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const n = z.length, M = []; for (let b = 0; b < B; b++) { const q = []; for (let j = 0; j <= Math.floor(H / block); j++) { const i = Math.floor(rnd() * (n - block + 1)); for (let k = 0; k < block; k++) q.push(z[i + k]); } M.push(Math.max(...cusum(q.slice(0, H), k0))); } return quant(M, 1 - fa);
  }
  function fit(train, cal, o = {}) {
    const { alpha = .01, k0 = .5, fa = .05, horizon = 30 } = o, c = fitCurve(train), E = expected(c, cal), z = zs(c, cal, E), r = c.rated;
    const q = [...z].filter((x, i) => fin(cal.P[i]) && fin(cal.V[i]) && E[i] > .05 * r && cal.P[i] > .005 * r && Math.abs(x) < 8);
    const d = daily(c, cal, E).map(x => x.v).filter(fin); if (d.length < 14 || q.length < 100) throw Error("The checking period needs at least 14 days with useful wind. Choose a longer one.");
    const zlo = quant(q, Math.max(0, alpha - 1 / (q.length + 1))), mu = med(d), sd = Math.max(1.4826 * med(d.map(x => Math.abs(x - mu))), .002);
    return { c, zlo, mu, sd, k0, h: calibrate(d.map(x => (x - mu) / sd), k0, fa, horizon) };
  }
  function run(m, g) {
    const { c } = m, r = c.rated, E = expected(c, g), z = zs(c, g, E), n = E.length, S = new Uint8Array(n), loss = new Float64Array(n);
    for (let i = 0; i < n; i++) { S[i] = !(fin(g.V[i]) && fin(g.P[i])) ? 0 : E[i] <= .05 * r ? 1 : g.P[i] <= .005 * r ? 4 : z[i] < m.zlo ? 3 : 2; if (S[i] > 2) loss[i] = Math.max(E[i] - g.P[i], 0) / 6000; }
    const days = daily(c, g, E), Z = days.map(d => (d.v - m.mu) / m.sd), Q = cusum(Z, m.k0); days.forEach((d, i) => { d.S = Q[i]; d.alarm = Q[i] > m.h; });
    const ev = []; let e = null, gap = 0;                       // join stops / under-production separated by 30 minutes or less
    for (let i = 0; i < n; i++) if (S[i] > 2) { if (e) e.to = i; else e = { from: i, to: i, stop: 0, low: 0, mwh: 0 }; S[i] === 4 ? e.stop++ : e.low++; e.mwh += loss[i]; gap = 0; }
      else if (e && ++gap > 3) { if (e.stop + e.low >= 3) ev.push(e); e = null; } if (e && e.stop + e.low >= 3) ev.push(e);
    ev.forEach(x => { x.start = g.t[x.from]; x.hours = (x.to - x.from + 1) / 6; x.kind = x.stop >= x.low ? "Stopped" : "Under-producing"; });
    const count = [0, 0, 0, 0, 0], mwh = [0, 0, 0, 0, 0]; for (let i = 0; i < n; i++) { count[S[i]]++; mwh[S[i]] += loss[i]; }
    return { E, z, S, loss, days, ev, count, mwh };
  }
  return { parse, slice, fit, run, expected, STATES };
})();
if (typeof module !== "undefined") module.exports = WG;
