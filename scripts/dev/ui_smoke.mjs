// Drive headless Edge over CDP: search, infinite scroll, shortcuts, queue view. usage: node ui_smoke.mjs <port> <outdir>
import { spawn } from "node:child_process";
import { writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [port, outDir] = process.argv.slice(2);
const edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const profile = mkdtempSync(join(tmpdir(), "edge-smoke-"));
const proc = spawn(edge, ["--headless=new", "--remote-debugging-port=9333", `--user-data-dir=${profile}`,
  "--window-size=1400,900", "--autoplay-policy=no-user-gesture-required", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let targets;
for (let i = 0; i < 40; i++) {
  try { targets = await (await fetch("http://127.0.0.1:9333/json")).json(); break; } catch { await sleep(250); }
}
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0; const pending = new Map(); const errors = [];
ws.addEventListener("message", (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push("console.error: " + m.params.args.map((a) => a.value ?? a.description).join(" "));
});
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }); return r.result?.result?.value ?? r.result?.exceptionDetails?.exception?.description; };
const shot = async (name) => { const r = await send("Page.captureScreenshot", { format: "png" }); writeFileSync(join(outDir, name), Buffer.from(r.result.data, "base64")); };
const key = async (k, code) => { await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, text: k.length === 1 ? k : undefined }); await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code }); };
const waitFor = async (expr, ms = 30000) => { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (await ev(expr)) return true; await sleep(300); } return false; };

await send("Runtime.enable"); await send("Page.enable");
await send("Page.navigate", { url: `http://127.0.0.1:${port}/` });
await waitFor("!!window.app");
await sleep(800);
console.log("errors after load:", errors.length);

await ev(`document.querySelector('.mode-tab[data-mode=top]').click(); app.searchInput.value='queen'; app.executeSearch(); 1`);
console.log("first page:", await waitFor("document.querySelectorAll('#items-list .result-card').length >= 10"),
  await ev("document.querySelectorAll('#items-list .result-card').length"),
  "load-more row:", await ev("!!document.querySelector('.load-more-row')"));
await shot("1-search.png");
for (let i = 0; i < 3; i++) {
  const before = await ev("document.querySelectorAll('#items-list .result-card').length");
  await ev("const l=document.getElementById('items-list'); l.scrollTop=l.scrollHeight; 1");
  await waitFor(`document.querySelectorAll('#items-list .result-card').length > ${before}`, 20000);
  console.log(`after scroll ${i + 1}:`, await ev("document.querySelectorAll('#items-list .result-card').length"),
    "page", await ev("app.searchPaging.page"), "hasMore", await ev("app.searchPaging.hasMore"));
}
const ids = await ev("JSON.stringify(app.searchResults.map(r=>r.id))");
const arr = JSON.parse(ids); console.log("duplicate ids:", arr.length - new Set(arr).size);
await shot("2-scrolled.png");
console.log("history datalist:", await ev("document.querySelectorAll('#search-history option').length"));

await ev("document.activeElement.blur(); 1");
await key("?", "Slash");
console.log("help open:", await ev("!document.getElementById('qol-help').classList.contains('hidden')"));
await shot("3-help.png");
await key("Escape", "Escape");
await key("]", "BracketRight"); await key("]", "BracketRight");
console.log("offset after ]]:", await ev("app.settings.lyricsOffsetMs"), "osd:", await ev("document.getElementById('qol-osd')?.textContent"));
await key("\\", "Backslash");
console.log("offset after reset:", await ev("app.settings.lyricsOffsetMs"));
await key("ArrowDown", "ArrowDown");
console.log("volume:", await ev("app.audio.volume"));
// xss check: a title with markup must be shown as text
await ev(`app.handleSearchPayload({type:'tracks', tracks:[{id:'x', title:'<img src=x onerror=window.__xss=1>', artist:'A & B', duration:'1:00', karaoke_check_pending:false}], has_more:false}); 1`);
await sleep(300);
console.log("xss fired:", await ev("!!window.__xss"), "title text:", await ev("document.querySelector('.result-title').textContent"));
// artist mode + paging
await ev("document.getElementById('items-list').innerHTML=''; 1"); await ev(`document.querySelector('.mode-tab[data-mode=artist]').click(); app.searchInput.value='Taylor Swift'; app.executeSearch(); 1`);
await waitFor("app.currentSearchView==='candidates' || document.querySelectorAll('#items-list .result-card').length>0", 40000);
if (await ev("app.currentSearchView==='candidates'")) {
  await ev("document.querySelector('.artist-candidate-card').click(); 1");
  await waitFor("document.querySelectorAll('#items-list .result-card').length>0", 40000);
}
console.log("artist first page:", await ev("document.querySelectorAll('#items-list .result-card').length"), "hasMore", await ev("app.searchPaging.hasMore"));
await ev("const l=document.getElementById('items-list'); l.scrollTop=l.scrollHeight; 1");
await waitFor("document.querySelectorAll('#items-list .result-card').length>25", 20000);
console.log("artist after scroll:", await ev("document.querySelectorAll('#items-list .result-card').length"));
console.log("artist hasMore now:", await ev("app.searchPaging.hasMore"), "page", await ev("app.searchPaging.page"));
console.log("JS errors:", JSON.stringify(errors, null, 1));
ws.close(); proc.kill();
process.exit(0);
