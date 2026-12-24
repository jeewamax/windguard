/* Daily check without a browser. Same engine as the web app. Needs Node.js 18 or newer, no packages.
   node app/watch.js FOLDER --learn 2013-01-01 [--day 2014-06-02] [--out report.html] [--price 80 --currency EUR]
                     [--webhook https://... --webhook-type slack|teams|wecom|dingtalk|feishu|json] [--state last.json]
   FOLDER holds one CSV per turbine with the same columns, and optionally an alarm log (start, end, turbine, text).
   With --state only new, worse and cleared notices are sent. Exit code: 2 = something urgent, 0 = nothing urgent, 1 = error. */
const fs = require("fs"), C = require("./check.js"), a = process.argv.slice(2), opt = k => { const i = a.indexOf("--" + k); return i < 0 ? null : a[i + 1]; }, dir = a[0];
if (!dir || dir.startsWith("--")) { console.error("Usage: node app/watch.js FOLDER --learn YYYY-MM-DD [--day YYYY-MM-DD] [--out report.html] [--price 80] [--webhook URL --webhook-type slack] [--state last.json]"); process.exit(1); }
(async () => {
  try {
    const { html, ...r } = C.run(dir, { learn: opt("learn"), day: opt("day"), price: opt("price"), currency: opt("currency") }), f = opt("out") || "report.html"; fs.writeFileSync(f, html); fs.writeFileSync(f.replace(/\.html?$/i, "") + ".json", JSON.stringify(r, null, 1));
    console.log(r.day); r.notices.forEach(n => console.log(`[${n.urgency}] ${n.turbine}: ${n.message} (since ${n.since})`)); if (!r.notices.length) console.log("All turbines look normal."); r.energy_30_days.forEach(e => console.log(`    ${e.turbine}: made ${e.made_MWh} MWh, lost ${e.lost_MWh} MWh, stopped ${e.stopped_hours} h in 30 days`));
    const s = opt("state"), old = s && fs.existsSync(s) ? JSON.parse(fs.readFileSync(s, "utf8")).notices : null, c = C.changes(old, r.notices), u = opt("webhook");
    if (u && c.fresh.length + c.worse.length + c.gone.length) { await C.send(u, opt("webhook-type") || "slack", r, c); console.log("Message sent."); } if (s) fs.writeFileSync(s, JSON.stringify(r)); // saved only after the message went out, so a failed message is tried again
    process.exitCode = r.notices.some(n => n.urgency > 2) ? 2 : 0;
  } catch (e) { console.error("Error: " + e.message); process.exitCode = 1; }
})();
