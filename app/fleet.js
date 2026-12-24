/* WindGuard 2 engine: same method as windguard/fleet.py. Hourly data, several turbines, many temperature channels. */
const FG = (() => {
  const H = 36e5, DAY = 24, fin = Number.isFinite;
  const quant = (a, q) => { if (!a.length) return NaN; const s = Float64Array.from(a).sort(), i = (s.length - 1) * q, l = Math.floor(i); return s[l] + (s[Math.min(l + 1, s.length - 1)] - s[l]) * (i - l); };
  const med = a => quant(a, .5), nan = n => new Float64Array(n).fill(NaN);
  const interp = (x, X, Y) => { const n = X.length; if (!fin(x)) return NaN; if (x <= X[0]) return Y[0]; if (x >= X[n - 1]) return Y[n - 1]; let l = 0, h = n - 1; while (h - l > 1) { const m = (l + h) >> 1; X[m] <= x ? l = m : h = m; } return Y[l] + (Y[h] - Y[l]) * (x - X[l]) / (X[h] - X[l]); };

  // ---------- reading files ----------
  function table(text) { const L = text.replace(/^\ufeff/, "").split(/\r?\n/).filter(l => l.trim()); if (L.length < 2) throw Error("The file is empty."); const sep = [";", "\t", ","].find(s => L[0].split(s).length > 2) || ","; return { sep, head: L[0].split(sep).map(h => h.replace(/"/g, "").trim()), rows: L.slice(1) }; }
  const time = s => { s = (s || "").replace(/"/g, "").trim(); let m; if (m = s.match(/^(\d{4})[-\/](\d\d?)[-\/](\d\d?)[ T]?(\d\d?)?:?(\d\d)?/)) return Date.UTC(m[1], m[2] - 1, m[3], m[4] || 0, m[5] || 0); if (m = s.match(/^(\d\d?)[ .\/-](\d\d?)[ .\/-](\d{4}) +(\d\d?):(\d\d)/)) return Date.UTC(m[3], m[2] - 1, m[1], m[4], m[5]); return NaN; };
  function guess(head) { const f = (re, no) => head.findIndex(h => re.test(h) && !(no && no.test(h))); const g = { time: f(/date|time/i), P: f(/power|^p$|pwr/i, /theor|react|temp|panel/i), V: f(/wind.?sp|^v$|^ws|wspd/i), Ta: f(/outside|ambient|external|exltmp|outdoor/i), id: f(/^turbine|turbine.?id|^wt$|^asset/i) }; const used = new Set(Object.values(g)); g.T = head.map((h, i) => i).filter(i => !used.has(i) && /temp|tmp|brg|bear|gbx|gear|gen|wind.?ing|transf|oil|nacelle|water|cool|conv/i.test(head[i]) && !/press|speed|rpm|min|max|std/i.test(head[i])); return g; }
  /* files: [{name, table}], map: column numbers. Returns turbines on one common hourly grid. */
  function build(files, map) {
    const B = new Map(); let a = Infinity, b = -Infinity, bad = 0; const names = map.T.map(i => files[0].table.head[i]);
    for (const f of files) { const { sep, rows } = f.table, C = [map.P, map.V, map.Ta, ...map.T], num = s => { if (s == null || s === "") return NaN; if (sep === ";") s = s.replace(",", "."); return +s; };
      for (const l of rows) { const c = l.split(sep), t = time(c[map.time]); if (!fin(t)) { bad++; continue; } const h = Math.floor(t / H), id = map.id >= 0 ? c[map.id].replace(/"/g, "") : f.name; let q = B.get(id); if (!q) B.set(id, q = new Map()); let r = q.get(h); if (!r) { q.set(h, r = { s: new Float64Array(C.length), n: new Uint16Array(C.length) }); if (h < a) a = h; if (h > b) b = h; } for (let j = 0; j < C.length; j++) { const v = C[j] < 0 ? NaN : num(c[C[j]]); if (fin(v)) { r.s[j] += v; r.n[j]++; } } } }
    if (!B.size) throw Error("No date could be read. Use 2018-01-31 14:20 or 31.01.2018 14:20 (day first)."); if (b - a > 4e5) throw Error("The dates cover more than 45 years. Please check the date column.");
    a = Math.floor(a / DAY) * DAY; const n = (Math.floor(b / DAY) + 1) * DAY - a, T = [];
    for (const [id, q] of B) { const o = { id, P: nan(n), V: nan(n), Ta: nan(n), T: names.map(() => nan(n)) }, A = [o.P, o.V, o.Ta, ...o.T]; for (const [h, r] of q) A.forEach((x, j) => { if (r.n[j]) x[h - a] = r.s[j] / r.n[j]; }); for (let i = 0; i < n; i++) if (!(o.Ta[i] >= -30 && o.Ta[i] <= 50)) o.Ta[i] = NaN; T.push(o); }
    T.sort((x, y) => String(x.id).localeCompare(String(y.id), undefined, { numeric: true })); return { t0: a * H, n, days: n / DAY, comps: names, T, bad, rated: quant(T.flatMap(o => [...o.P].filter(fin)), .998) };
  }

  // ---------- thermal models ----------
  const ewm = (x, hl) => { const a = .5 ** (1 / hl), o = nan(x.length); let s = NaN; for (let i = 0; i < x.length; i++) { if (fin(x[i])) s = fin(s) ? a * s + (1 - a) * x[i] : x[i]; o[i] = s; } return o; };
  function features(d, R) { const p = d.P.map(x => fin(x) ? Math.max(0, Math.min(1.2, x / R)) : NaN), A = d.Ta.map(x => x / 10), p1 = ewm(p, 1), p6 = ewm(p, 6), A6 = ewm(A, 6); return [A, A6, p, p1, p6, p.map(x => x * x), p1.map(x => x * x), p1.map((x, i) => x * A[i])]; }
  const running = (d, R) => { const r = new Uint8Array(d.P.length); for (let i = 1; i < r.length; i++) r[i] = d.P[i] > .04 * R && d.P[i - 1] > .04 * R ? 1 : 0; return r; };
  const okT = y => y > 1 && y < 150;
  function solve(A, b) { const n = b.length; for (let i = 0; i < n; i++) { let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[p][i])) p = r; [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]]; for (let r = i + 1; r < n; r++) { const f = A[r][i] / A[i][i]; for (let c = i; c < n; c++) A[r][c] -= f * A[i][c]; b[r] -= f * b[i]; } } const x = Array(n).fill(0); for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let c = i + 1; c < n; c++) s -= A[i][c] * x[c]; x[i] = s / A[i][i]; } return x; }
  /* S: list of [X (columns), y, use (0/1)] so that several turbines can train one model */
  function ridge(S, lam = 1) {
    const K = S[0][0].length; let ok = S.map(([X, y, u]) => y.map((v, i) => u[i] && okT(v) && X.every(c => fin(c[i])) ? 1 : 0)), m;
    for (let it = 0; it < 2; it++) { let n = 0, my = 0; const mu = Array(K).fill(0), sd = Array(K).fill(0);
      S.forEach(([X, y], s) => { for (let i = 0; i < y.length; i++) if (ok[s][i]) { n++; my += y[i]; for (let k = 0; k < K; k++) mu[k] += X[k][i]; } }); if (n < 300) return null; my /= n; for (let k = 0; k < K; k++) mu[k] /= n;
      S.forEach(([X, y], s) => { for (let i = 0; i < y.length; i++) if (ok[s][i]) for (let k = 0; k < K; k++) sd[k] += (X[k][i] - mu[k]) ** 2; }); for (let k = 0; k < K; k++) sd[k] = Math.sqrt(sd[k] / n) + 1e-9;
      const A = Array.from({ length: K }, (_, i) => Array.from({ length: K }, (_, j) => i === j ? lam : 0)), b = Array(K).fill(0), z = Array(K);
      S.forEach(([X, y], s) => { for (let i = 0; i < y.length; i++) if (ok[s][i]) { for (let k = 0; k < K; k++) z[k] = (X[k][i] - mu[k]) / sd[k]; const e = y[i] - my; for (let k = 0; k < K; k++) { b[k] += z[k] * e; for (let j = 0; j <= k; j++) A[k][j] += z[k] * z[j]; } } }); for (let k = 0; k < K; k++) for (let j = 0; j < k; j++) A[j][k] = A[k][j];
      m = { mu, sd, b0: my, b: solve(A, b), n }; if (it) break;
      const E = S.map(([X, y]) => { const f = predict(m, X); return y.map((v, i) => v - f[i]); }), all = []; E.forEach((e, s) => e.forEach((v, i) => ok[s][i] && all.push(v))); const c = med(all), w = 1.4826 * med(all.map(v => Math.abs(v - c))); ok = ok.map((o, s) => o.map((v, i) => v && Math.abs(E[s][i]) < 4 * w ? 1 : 0)); }
    return m;
  }
  function predict(m, X) { const n = X[0].length, o = new Float64Array(n); for (let i = 0; i < n; i++) { let s = m.b0; for (let k = 0; k < m.b.length; k++) s += m.b[k] * (X[k][i] - m.mu[k]) / m.sd[k]; o[i] = s; } return o; }
  const daily = (x, need = 4) => { const D = x.length / DAY, o = nan(D); for (let d = 0; d < D; d++) { const v = []; for (let i = d * DAY; i < (d + 1) * DAY; i++) if (fin(x[i])) v.push(x[i]); if (v.length >= need) o[d] = med(v); } return o; };
  const roll = (x, w = 14, need = 4) => x.map((_, i) => { const v = []; for (let j = Math.max(0, i - w + 1); j <= i; j++) if (fin(x[j])) v.push(x[j]); return v.length >= need ? med(v) : NaN; });

  // ---------- sensor identity ----------
  function channelCheck(d, X, on, M, gap = 4, ratio = .5, share = .3) {
    const J = M.map((m, i) => m ? i : -1).filter(i => i >= 0), F = J.map(j => predict(M[j], X)), D = d.P.length / DAY, out = [];
    for (let q = 0; q < D; q++) { const ix = []; for (let i = q * DAY; i < (q + 1) * DAY; i++) if (on[i]) ix.push(i); if (ix.length < 4) { out.push(null); continue; } const which = [], stuck = [], imp = []; let P0 = [];
      ix.forEach(i => P0.push(d.P[i])); const mp = P0.reduce((a, b) => a + b, 0) / P0.length, varies = Math.sqrt(P0.reduce((a, b) => a + (b - mp) ** 2, 0) / P0.length);
      let up = 0, down = 0; J.forEach((c, a) => { const y = d.T[c]; let sg = 0, own = NaN, best = Infinity, bj = -1, bad = 0, lo = Infinity, hi = -Infinity; ix.forEach(i => { if (y[i] < -30 || y[i] > 150) bad++; if (y[i] < lo) lo = y[i]; if (y[i] > hi) hi = y[i]; });
        F.forEach((f, b) => { let s = 0, n = 0; for (const i of ix) if (fin(y[i]) && fin(f[i])) { s += Math.abs(y[i] - f[i]); n++; if (a === b) sg += y[i] - f[i]; } const e = n ? s / n : NaN; if (a === b) own = e; else if (e < best) { best = e; bj = b; } }); if (own > gap && best < ratio * own) { which.push([c, J[bj]]); sg > 0 ? up++ : down++; } if (bad > ix.length / 2) imp.push(c); if (hi - lo < .02 && varies > .05 * d.R) stuck.push(c); });
      out.push({ n: which.length, share: which.length / J.length, flag: which.length / J.length >= share && up > 1 && down > 1, which, stuck, imp }); }
    return out;
  }
  const confirmed = (C, i) => !!(C[i]?.flag && (C.slice(Math.max(0, i - 3), i).some(x => x?.flag) || C.slice(i + 1, i + 4).some(x => x?.flag)));

  // ---------- performance ----------
  const BIN = .5, NB = 60, CX = Array.from({ length: NB }, (_, j) => j * BIN + BIN / 2);
  const dens = d => d.V.map((v, i) => v * Math.cbrt(288.15 / (273.15 + (fin(d.Ta[i]) ? d.Ta[i] : 15))));
  function curve(V0, P0, use) { const V = [], P = []; V0.forEach((v, i) => { if (use(i) && fin(v) && fin(P0[i]) && v >= 0 && v < NB * BIN) { V.push(v); P.push(P0[i]); } }); if (V.length < 500) return null; const rated = quant(P, .995), stop = V.map((v, i) => v > 4 && P[i] <= .005 * rated); let keep = stop.map(s => !s), c;
    for (let r = 0; r < 4; r++) { const B = Array.from({ length: NB }, () => []); V.forEach((v, i) => keep[i] && B[Math.floor(v / BIN)].push(P[i])); const X = [], M = [], S = []; B.forEach((p, j) => { if (p.length >= 20) { const m = med(p); X.push(CX[j]); M.push(m); S.push(1.4826 * med(p.map(x => Math.abs(x - m)))); } }); if (X.length < 5) return null; let top = -Infinity; c = { rated, med: CX.map(x => top = Math.max(top, interp(x, X, M))), s: CX.map(x => Math.max(interp(x, X, S), .005 * rated)) }; keep = V.map((v, i) => Math.abs(P[i] - interp(v, CX, c.med)) <= 4 * interp(v, CX, c.s) && !stop[i]); } return c; }
  const cusum = (z, k = .5) => { let a = 0; return z.map(x => { if (fin(x)) a = Math.max(0, a - Math.max(-5, Math.min(5, x)) - k); return a; }); };
  function calibrate(z, H = 21, fa = .05, B = 2000, bl = 3) { let s = 12345; const rnd = () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; const M = []; for (let b = 0; b < B; b++) { const q = []; while (q.length < H) { const i = Math.floor(rnd() * (z.length - bl + 1)); q.push(...z.slice(i, i + bl)); } M.push(Math.max(...cusum(q.slice(0, H)))); } return quant(M, 1 - fa); }

  // ---------- everything for the whole fleet ----------
  /* learn: day number where learning ends. Returns daily series per turbine. */
  function analyse(F, learn, calDays = 60) {
    const N = F.days, C = F.comps.length, R = F.rated, L = learn * DAY; if (learn < 60) throw Error("Learning needs at least 60 days. Choose a later date."); if (N - learn < 14) throw Error("There must be at least 14 days after the learning date.");
    const W = F.T.map(d => { d.R = R; return { id: d.id, X: features(d, R), on: running(d, R) }; });
    // first models find data faults, then the faulty days are taken out of learning
    const fit = (w, d, u) => F.comps.map((_, c) => ridge([[w.X, d.T[c], u]]));
    W.forEach((w, k) => { const d = F.T[k], u = w.on.map((v, i) => v && i < L ? 1 : 0); w.M = fit(w, d, u); w.chk = channelCheck(d, w.X, w.on, w.M); w.badDay = Array.from({ length: N }, (_, i) => confirmed(w.chk, i)); if (w.badDay.slice(0, learn).some(Boolean)) { w.M = fit(w, d, u.map((v, i) => v && !w.badDay[Math.floor(i / DAY)] ? 1 : 0)); w.chk = channelCheck(d, w.X, w.on, w.M); w.badDay = Array.from({ length: N }, (_, i) => confirmed(w.chk, i)); } w.ok = w.on.map((v, i) => v && !w.badDay[Math.floor(i / DAY)] ? 1 : 0); });
    W.forEach((w, k) => { const d = F.T[k], peers = W.length > 2;
      w.own = F.comps.map((_, c) => { if (!w.M[c]) return nan(N); const f = predict(w.M[c], w.X); return daily(d.T[c].map((y, i) => w.ok[i] && okT(y) ? y - f[i] : NaN)); });
      w.level = F.comps.map((_, c) => { const m = peers ? ridge(W.flatMap((v, j) => j === k ? [] : [[v.X, F.T[j].T[c], v.ok.map((a, i) => a && i < L ? 1 : 0)]])) : w.M[c]; if (!m) return nan(N); const f = predict(m, w.X); return daily(d.T[c].map((y, i) => w.ok[i] && okT(y) ? y - f[i] : NaN)); });
      const V = dens(d); w.curve = curve(V, d.P, i => i < L); w.E = w.curve ? V.map(v => interp(v, CX, w.curve.med)) : nan(d.P.length);
      w.perf = daily(d.P.map((p, i) => { const e = w.E[i]; return !w.badDay[Math.floor(i / DAY)] && p > .02 * R && e > .1 * R && e < .9 * R && p > .5 * e ? p / e - 1 : NaN; }));
      w.stop = new Float64Array(N); w.lost = new Float64Array(N); w.made = new Float64Array(N); w.data = new Float64Array(N); for (let i = 0; i < d.P.length; i++) { const q = Math.floor(i / DAY), e = w.E[i], p = d.P[i]; if (!fin(p)) continue; w.data[q]++; w.made[q] += Math.max(p, 0) / 1e3; if (e > .05 * R && p <= .005 * R) w.stop[q]++; if (e > .05 * R && p < .8 * e) w.lost[q] += (e - Math.max(p, 0)) / 1e3; } });
    const rel = (key, k, c) => { const get = w => c == null ? w[key] : w[key][c], a = get(W[k]); return a.map((v, i) => { const o = []; W.forEach((w, j) => { const q = get(w)[i]; if (j !== k && fin(q)) o.push(q); }); return W.length < 3 ? v : o.length >= 2 ? v - med(o) : NaN; }); };
    W.forEach((w, k) => { w.levelRoll = w.level.map(x => roll(x)); w.change = F.comps.map((_, c) => rel("own", k, c)); w.changeRoll = w.change.map(x => roll(x)); w.pr = rel("perf", k); const z0 = []; let e = learn; for (; e < N && z0.length < calDays; e++) if (fin(w.pr[e])) z0.push(w.pr[e]); w.calEnd = e; if (z0.length >= 20) { w.mu = med(z0); w.sd = Math.max(1.4826 * med(z0.map(x => Math.abs(x - w.mu))), .002); w.h = calibrate(z0.map(x => (x - w.mu) / w.sd)); } });
    return { W, learn, N, comps: F.comps, t0: F.t0, rated: R };
  }
  const limit = n => /gen|wind.?ing|transf/i.test(n) && !/gbx|gear/i.test(n) ? 8 : 4;
  /* what an operator would have seen on day `q` (only data up to that day is used, after learning) */
  function status(A, k, q, sens = 1) {
    const w = A.W[k], o = [], since = f => { let i = q, last = q; while (i >= 0 && q - i < 1200) { const v = f(i); if (v === false) break; if (v) last = i; i--; } return last; };
    const back = (f, n) => { for (let i = q; i > q - n && i >= 0; i--) if (f(i)) return i; return -1; };
    const b = back(i => w.chk[i]?.flag && [i - 1, i - 2, i - 3].some(j => w.chk[j]?.flag), 7); if (b >= 0) { const c = w.chk[b]; let s = b, g = 0; for (let i = b; i >= 0 && g < 4; i--) if (w.chk[i]?.flag) { s = i; g = 0; } else g++; o.push({ type: "sensor", sev: 3, since: s, n: c.n, of: A.comps.length, which: c.which, stuck: [] }); }
    let st = 0, dt = 0; for (let i = Math.max(0, q - 6); i <= q; i++) { st += w.stop[i]; dt += w.data[i]; } if (st > 24) o.push({ type: "stop", sev: st > 72 ? 3 : 2, hours: st, since: since(i => w.data[i] ? w.stop[i] > 0 || w.made[i] < 1 : null) }); if (dt === 0) o.push({ type: "nodata", sev: 1, since: since(i => w.data[i] ? false : true) });
    if (b < 0) { const hot = []; A.comps.forEach((n, c) => { const l = w.levelRoll[c][q], g = w.changeRoll[c][q], T = limit(n) * sens; if (l > T) hot.push({ c, v: l, kind: "level", since: since(i => fin(w.levelRoll[c][i]) ? w.levelRoll[c][i] > T * .75 : null) }); else if (g > T) hot.push({ c, v: g, kind: "change", since: since(i => fin(w.changeRoll[c][i]) ? w.changeRoll[c][i] > T * .75 : null) }); }); if (hot.length) { hot.sort((x, y) => y.v / limit(A.comps[y.c]) - x.v / limit(A.comps[x.c])); o.push({ type: "heat", sev: hot.length > 2 ? 2 : 1, hot, since: Math.min(...hot.map(x => x.since)) }); }
      if (w.h && q >= w.calEnd) { const z = []; for (let i = Math.max(w.calEnd, q - 20); i <= q; i++) z.push((w.pr[i] - w.mu) / w.sd); const s = cusum(z), a = s.findIndex(x => x > w.h); if (a >= 0 && z.filter(fin).length > 6) { const v = []; for (let i = Math.max(w.calEnd, q - 20); i <= q; i++) if (fin(w.pr[i])) v.push(w.pr[i] - w.mu); if (med(v) < -.015) o.push({ type: "loss", sev: 2, v: med(v), since: Math.max(w.calEnd, q - 20) + a }); } } }
    return o.sort((x, y) => y.sev - x.sev);
  }
  /* practice faults */
  function inject(F, k, kind, day, seed = 1) { const d = F.T[k], c = { ...d, P: d.P.slice(), V: d.V.slice(), T: d.T.map(x => x.slice()) }, a = day * DAY, n = d.P.length; if (kind === "loss") for (let i = a; i < n; i++) if (c.P[i] > 0 && c.P[i] < .95 * F.rated) c.P[i] *= .93; if (kind === "heat") F.comps.forEach((m, j) => { if (/gbx|gear/i.test(m) && !/water/i.test(m)) for (let i = a; i < n; i++) if (c.P[i] > .04 * F.rated) c.T[j][i] += Math.min(7, 7 * (i - a) / (30 * DAY)); }); if (kind === "mix") { const s = d.T.length; for (let j = 0; j < s; j++) for (let i = a; i < n; i++) c.T[j][i] = d.T[(j + 5) % s][i]; } if (kind === "stop") for (let i = a; i < Math.min(n, a + 10 * DAY); i++) c.P[i] = fin(c.P[i]) ? -5 : NaN; return { ...F, T: F.T.map((x, j) => j === k ? c : x) }; }
  return { time, table, guess, build, analyse, status, inject, limit, DAY, H };
})();
if (typeof module !== "undefined") module.exports = FG;
