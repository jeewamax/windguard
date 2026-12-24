/* WindGuard for a team: one computer runs this, everybody opens the web page. Needs Node.js 18 or newer, no packages.
   node app/server.js FOLDER --learn 2013-01-01 [--port 8080] [--every 15] [--price 80 --currency EUR] [--webhook URL --webhook-type slack]
   By default only this computer can open it. For the office network add --host 0.0.0.0 and set WINDGUARD_PASSWORD; put it behind HTTPS before using it over the internet.
   FOLDER is read again every 15 minutes. When a file has changed, a new check runs and new notices are sent. The work list and the history are kept in FOLDER/windguard-data. */
const http = require("http"), fs = require("fs"), path = require("path"), crypto = require("crypto"), { fork } = require("child_process");
const C = require("./check.js"), a = process.argv.slice(2), opt = (k, d) => { const i = a.indexOf("--" + k); return i < 0 ? d : a[i + 1]; };
if (process.env.WG_WORKER) { try { process.send({ ok: C.run(process.env.WG_WORKER, JSON.parse(process.env.WG_OPT)) }, () => process.exit(0)); } catch (e) { process.send({ error: e.message }, () => process.exit(0)); } return; }
const dir = a[0]; if (!dir || dir.startsWith("--") || !fs.existsSync(dir)) { console.error("Usage: node app/server.js FOLDER --learn YYYY-MM-DD [--port 8080]"); process.exit(1); }
const host = opt("host", "127.0.0.1"), port = +opt("port", 8080), PW = process.env.WINDGUARD_PASSWORD || "", hook = opt("webhook"), kind = opt("webhook-type", "slack"), O = { learn: opt("learn"), day: opt("day"), price: opt("price"), currency: opt("currency", "EUR") };
if (!/^(127\.|localhost$|::1$)/.test(host) && PW.length < 8) { console.error("Other computers could open this page. Set WINDGUARD_PASSWORD (at least 8 characters) first."); process.exit(1); } if (hook && !C.BODY[kind]) { console.error("Unknown --webhook-type. Use " + Object.keys(C.BODY).join(", ")); process.exit(1); }
const keep = path.join(dir, "windguard-data"); fs.mkdirSync(keep, { recursive: true }); const at = f => path.join(keep, f), read = (f, d) => { if (!fs.existsSync(at(f))) return d; return JSON.parse(fs.readFileSync(at(f), "utf8")); }, write = (f, x) => { fs.writeFileSync(at(f + ".tmp"), JSON.stringify(x, null, 1)); fs.renameSync(at(f + ".tmp"), at(f)); };
let jobs = read("jobs.json", {}), last = read("last.json", null), html = "", busy = false, seen = "", error = "", checked = null;
async function check() {
  if (busy) return; const now = C.list(dir), sig = JSON.stringify(now); if (sig === seen) return; if (now.some(f => Date.now() - f.time < 5000)) return setTimeout(check, 6000); /* a file is still being copied */ busy = true;
  try { const m = await new Promise((ok, no) => { const p = fork(__filename, [], { env: { ...process.env, WG_WORKER: dir, WG_OPT: JSON.stringify({ ...O, jobs: Object.values(jobs).filter(j => !j.done) }) } }); let got; p.on("message", x => got = x); p.on("exit", c => got ? ok(got) : no(Error("The check stopped with code " + c))); p.on("error", no); }); if (m.error) throw Error(m.error);
    const { html: h, ...r } = m.ok, c = C.changes(last?.notices, r.notices); html = h; checked = new Date().toISOString(); if (c.fresh.length + c.worse.length + c.gone.length) { if (hook) await C.send(hook, kind, r, c); fs.appendFileSync(at("history.jsonl"), JSON.stringify({ at: checked, day: r.day, ...c }) + "\n"); } last = r; write("last.json", r); seen = sig; error = ""; console.log(`${checked} checked ${r.day}: ${r.notices.length} notices, ${c.fresh.length} new`);
  } catch (e) { error = e.message; console.error("Check failed: " + e.message + " It will be tried again."); } finally { busy = false; } }
const TYPE = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".csv": "text/csv; charset=utf-8", ".json": "application/json" }, same = (x, y) => { const h = s => crypto.createHash("sha256").update(s).digest(); return crypto.timingSafeEqual(h(x), h(y)); };
const srv = http.createServer((q, s) => {
  const out = (c, b, t = "application/json", x = {}) => { s.writeHead(c, { "Content-Type": t, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", ...x }); s.end(q.method === "HEAD" ? "" : typeof b === "string" || Buffer.isBuffer(b) ? b : JSON.stringify(b)); };
  try {
    const own = q.headers.host || ""; if (!PW && !/^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/.test(own)) return out(403, { error: "Wrong address" });
    if (PW) { const u = Buffer.from((q.headers.authorization || "").replace(/^Basic /, ""), "base64").toString(); if (!same(u.slice(u.indexOf(":") + 1), PW)) return out(401, "Password needed", "text/plain", { "WWW-Authenticate": 'Basic realm="WindGuard"' }); }
    const p = decodeURIComponent(new URL(q.url, "http://x").pathname);
    if (q.method === "GET" || q.method === "HEAD") {
      if (p === "/api/state") return out(200, { last, checked, busy, error, files: C.list(dir).map(f => f.name), options: O }); if (p === "/api/jobs") return out(200, Object.values(jobs)); if (p === "/report") return html ? out(200, html, TYPE[".html"]) : out(503, "The first check is still running.", "text/plain");
      if (p.startsWith("/files/")) { const n = p.slice(7); return C.list(dir).some(f => f.name === n) ? out(200, fs.readFileSync(path.join(dir, n)), TYPE[".csv"]) : out(404, { error: "No such file" }); }
      const f = path.join(__dirname, p === "/" ? "index.html" : p); if (!/^\/(index\.html|single\.html|fleet\.js|plus\.js|engine\.js|data\/[\w\/.-]+\.(csv|json))?$/.test(p) || p.includes("..") || !fs.existsSync(f)) return out(404, { error: "Not found" });
      let b = fs.readFileSync(f); if (path.extname(f) === ".html") b = String(b).replace("<head>", "<head><script>window.WG_SERVER=true</script>"); return out(200, b, TYPE[path.extname(f)]);
    }
    const m = p.match(/^\/api\/jobs\/([\w-]{1,40})$/); if (!m || !["PUT", "DELETE"].includes(q.method)) return out(405, { error: "Not allowed" }); const from = q.headers.origin; if (from && new URL(from).host !== own) return out(403, { error: "Wrong origin" });
    if (q.method === "DELETE") { delete jobs[m[1]]; write("jobs.json", jobs); return out(200, { ok: 1 }); } if (!/^application\/json/.test(q.headers["content-type"] || "")) return out(415, { error: "JSON only" });
    let b = "", big = false; q.on("data", d => { b += d; if (b.length > 2e4) { big = true; q.destroy(); } }); q.on("end", () => { if (big) return; try { const j = JSON.parse(b), t = (x, n) => typeof x === "string" ? x.slice(0, n) : ""; if (!t(j.text, 1)) return out(400, { error: "The job has no text" }); jobs[m[1]] = { id: m[1], text: t(j.text, 300), who: t(j.who, 60), due: t(j.due, 10), note: t(j.note, 500), found: t(j.found, 20), key: t(j.key, 80), done: !!j.done, made: +j.made || Date.now() }; write("jobs.json", jobs); out(200, jobs[m[1]]); } catch (e) { out(400, { error: "The job could not be read" }); } });
  } catch (e) { console.error(e.message); if (!s.headersSent) out(500, { error: "Server error" }); }
});
srv.on("error", e => { console.error(e.code === "EADDRINUSE" ? `Port ${port} is already in use. Choose another with --port.` : e.message); process.exit(1); });
srv.listen(port, host, () => { console.log(`WindGuard is ready: http://${host === "0.0.0.0" ? "this-computer" : host}:${port}`); check(); setInterval(check, Math.max(1, +opt("every", 15)) * 6e4); });
