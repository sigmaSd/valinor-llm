#!/usr/bin/env node
/* Headless screenshot + console-error check through Chrome/Edge DevTools. Zero dependencies.
 * Every run uses its own browser profile, so several can run at the same time.
 *
 *   node shot.mjs --url http://localhost:4874/?scenario=running --out shot.png
 *        [--size 1048x880] [--wait 1500] [--full] [--scheme dark|light] [--eval "js"] [--after 500]
 *
 * --eval (or --evalfile FILE) runs in the page after --wait, await is allowed, and a returned value is
 * printed; --after waits again before the capture. Exit code 2 means the page logged errors.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const args = {};
for (let i = 2; i < process.argv.length; i++) { const k = process.argv[i].replace(/^--/, ''); args[k] = process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[++i] : true; }
if (!args.url) { console.error('usage: node shot.mjs --url URL --out FILE [--size WxH] [--wait ms] [--full] [--scheme dark|light] [--eval js] [--after ms]'); process.exit(1); }
if (args.evalfile) args.eval = fs.readFileSync(String(args.evalfile), 'utf8'); // avoids shell quoting trouble
const [w, h] = String(args.size || '1048x880').split('x').map(Number);
const sleep = ms => new Promise(r => setTimeout(r, ms));

const exe = [process.env.CHROME_PATH, 'C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].find(p => p && fs.existsSync(p));
if (!exe) { console.error('No Chrome or Edge found; set CHROME_PATH.'); process.exit(1); }
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'valinor-shot-'));
const chrome = spawn(exe, ['--headless=new', '--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', '--hide-scrollbars', '--force-device-scale-factor=1', 'about:blank'], { stdio: 'ignore' });

let code = 0;
try {
  const portFile = path.join(profile, 'DevToolsActivePort');
  for (let i = 0; i < 100 && !(fs.existsSync(portFile) && fs.readFileSync(portFile, 'utf8').includes('\n')); i++) await sleep(100);
  const port = fs.readFileSync(portFile, 'utf8').split('\n')[0].trim();
  const page = (await (await fetch('http://127.0.0.1:' + port + '/json')).json()).find(t => t.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
  let id = 0;
  const waiting = new Map(), errors = [];
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id) { waiting.get(m.id)?.(m); waiting.delete(m.id); }
    else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
    else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map(a => a.value ?? a.description).join(' '));
    else if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') errors.push(m.params.entry.text + ' ' + (m.params.entry.url || ''));
  };
  const cdp = (method, params = {}) => new Promise(ok => { waiting.set(++id, ok); ws.send(JSON.stringify({ id, method, params })); });
  await cdp('Runtime.enable'); await cdp('Log.enable'); await cdp('Page.enable');
  await cdp('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
  await cdp('Emulation.setFocusEmulationEnabled', { enabled: true }); // headless pages are otherwise never focused
  if (args.scheme) await cdp('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: String(args.scheme) }] });
  const target = new URL(String(args.url));
  target.searchParams.set('isolate', '1'); // own fake backend, so parallel shots of one design don't share state
  await cdp('Page.navigate', { url: target.href });
  await sleep(Number(args.wait) || 1500);
  if (args.eval) {
    const r = await cdp('Runtime.evaluate', { expression: '(async()=>{' + (/\breturn\b|;/.test(args.eval) ? args.eval : 'return (' + args.eval + ')') + '})()', awaitPromise: true, returnByValue: true, userGesture: true });
    if (r.result.exceptionDetails) errors.push('eval: ' + (r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text));
    else if (r.result.result.value !== undefined) console.log('eval:', JSON.stringify(r.result.result.value));
    await sleep(Number(args.after) || 500);
  }
  const shot = await cdp('Page.captureScreenshot', { format: 'png', captureBeyondViewport: !!args.full, ...(args.full ? { clip: { x: 0, y: 0, width: w, height: (await cdp('Runtime.evaluate', { expression: 'document.documentElement.scrollHeight', returnByValue: true })).result.result.value, scale: 1 } } : {}) });
  if (args.out) { fs.mkdirSync(path.dirname(path.resolve(String(args.out))), { recursive: true }); fs.writeFileSync(String(args.out), Buffer.from(shot.result.data, 'base64')); console.log('saved', path.resolve(String(args.out))); }
  if (errors.length) { console.log('PAGE ERRORS (' + errors.length + '):'); [...new Set(errors)].slice(0, 12).forEach(e => console.log('  ' + e)); code = 2; } else console.log('no page errors');
  ws.close();
} catch (e) { console.error('shot failed:', e.message || e); code = 1; }
chrome.kill();
await sleep(300);
try { fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* temp dir */ }
process.exit(code);
