#!/usr/bin/env node
/* Valinor Launcher UI mock server — zero dependencies.
 *
 *   node tools/valinor-launcher/web-mock/server.mjs
 *
 * :4870 is the gallery. Each UI in designs.json gets its own port, its own fake backend and its own
 * localStorage, and is served from "/" exactly like the real exe does. Saving a file reloads the page.
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createBackend, SCENARIOS } from './mock-backend.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WEB = path.join(HERE, '..', 'web');
const HOST = '127.0.0.1';
const MIME = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'application/javascript; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png', '.json': 'application/json' };
// The only static paths the real exe routes (register_routes in valinor-launcher.cpp).
const EXE_ASSETS = new Set(['/index.html', '/style.css', '/app.js', '/tooltips.js', '/favicon.svg']);
const RELOAD = '<script>new EventSource("/__mock/reload").onmessage=()=>location.reload()</script>';

const manifest = () => JSON.parse(fs.readFileSync(path.join(HERE, 'designs.json'), 'utf8'));
const send = (res, code, type, body) => { res.writeHead(code, { 'Content-Type': type, 'Cache-Control': 'no-store', 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Content-Type' }); res.end(body); };
const json = (res, v, code = 200) => send(res, code, MIME['.json'], JSON.stringify(v));
const readBody = req => new Promise(ok => { let s = ''; req.on('data', c => { s += c; }); req.on('end', () => { try { ok(JSON.parse(s || '{}')); } catch { ok({}); } }); });
const sendFile = (res, f, extra = '') => fs.readFile(f, (err, buf) => (err ? send(res, 404, 'text/plain', 'Not found: ' + path.basename(f)) : send(res, 200, MIME[path.extname(f)] || 'application/octet-stream', extra ? buf.toString('utf8') + extra : buf)));

function serveDesign(d) {
  const dir = path.resolve(HERE, d.dir);
  const shared = createBackend(), isolated = new Map(); // ?isolate=1 gives one browser its own backend (used by shot.mjs)
  const clients = new Set();
  let timer = null;
  const reload = () => { clearTimeout(timer); timer = setTimeout(() => clients.forEach(c => c.write('data: reload\n\n')), 120); };
  fs.mkdirSync(dir, { recursive: true });
  fs.watch(dir, reload);

  http.createServer(async (req, res) => {
    const u = new URL(req.url, 'http://localhost'), p = u.pathname === '/' ? '/index.html' : u.pathname;
    if (req.method === 'OPTIONS') return send(res, 204, 'text/plain', '');
    let sid = (new RegExp('mock_' + d.id + '=(\\w+)').exec(req.headers.cookie || '') || [])[1];
    if (p === '/index.html' && u.searchParams.has('isolate')) {
      sid = Math.random().toString(36).slice(2);
      isolated.set(sid, createBackend());
      if (isolated.size > 40) isolated.delete(isolated.keys().next().value);
      res.setHeader('Set-Cookie', 'mock_' + d.id + '=' + sid + '; Path=/; SameSite=Lax');
    }
    const backend = isolated.get(sid) || shared;
    if (p === '/__mock/reload') { res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' }); res.write(':ok\n\n'); clients.add(res); req.on('close', () => clients.delete(res)); return; }
    if (p === '/__mock/scenario') {
      if (req.method === 'POST') { backend.setScenario((await readBody(req)).name); reload(); }
      return json(res, { name: backend.getScenario(), scenarios: SCENARIOS });
    }
    if (p.startsWith('/api/')) {
      const body = req.method === 'POST' ? await readBody(req) : {};
      const ms = backend.latency(req.method, p);
      if (ms) await new Promise(r => setTimeout(r, ms));
      try {
        const out = backend.handle(req.method, p, Object.fromEntries(u.searchParams), body);
        return out === null ? send(res, 404, 'text/plain', 'Not found') : json(res, out);
      } catch (e) { console.error('[mock]', d.id, req.method, p, e); return json(res, { ok: false, error: String(e) }, 500); }
    }
    if (!EXE_ASSETS.has(p)) return send(res, 404, 'text/plain', 'Not routed by the real launcher: ' + p);
    if (p === '/index.html' && u.searchParams.has('scenario')) backend.setScenario(u.searchParams.get('scenario'));
    const own = path.join(dir, p);
    const f = fs.existsSync(own) ? own : (p === '/tooltips.js' || p === '/favicon.svg') ? path.join(WEB, p) : own; // shared fallback
    sendFile(res, f, p === '/index.html' ? RELOAD : '');
  }).on('error', e => { console.error('[mock] ' + d.id + ' :' + d.port + ' ' + e.message); process.exit(1); }).listen(d.port, HOST);
}

const { gallery_port, designs } = manifest();
designs.forEach(serveDesign);
http.createServer((req, res) => {
  const p = new URL(req.url, 'http://localhost').pathname;
  if (p === '/') return sendFile(res, path.join(HERE, 'gallery.html'));
  if (p === '/favicon.svg') return sendFile(res, path.join(WEB, 'favicon.svg'));
  if (p === '/designs.json') return json(res, { ...manifest(), scenarios: SCENARIOS });
  send(res, 404, 'text/plain', 'Not found');
}).on('error', e => { console.error('[mock] gallery ' + e.message); process.exit(1); }).listen(gallery_port, HOST, () => {
  console.log('Gallery  http://localhost:' + gallery_port);
  designs.forEach(d => console.log(d.name.padEnd(9) + ' http://localhost:' + d.port));
});
