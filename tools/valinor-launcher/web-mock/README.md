# Launcher UI mock

Work on the launcher UI in a browser, without building the exe. Needs Node 22 or newer and nothing else.

```
node tools/valinor-launcher/web-mock/server.mjs
```

Open <http://localhost:4870>. The gallery shows every UI listed in `designs.json`, with a **State** menu
(running, first run, ROCm missing, restart pending and so on) and a **Window** menu for the launcher's window sizes.
Saving a file reloads the page. Changes to `mock-backend.mjs`, `server.mjs` or `designs.json` need a server restart.

| File | Purpose |
|---|---|
| `mock-backend.mjs` | Fake backend. Same routes and JSON as `launcher-core.cpp`, with simulated requests, telemetry and logs |
| `server.mjs` | One port, one backend and one localStorage per UI |
| `designs.json` | The UIs and their ports. `stack` is the shipping UI in `../web`, so edits there show up here and in the next build. To compare another UI, add its folder and a port |
| `shot.mjs` | Headless screenshot and console-error check |

This folder is a sibling of `web/` on purpose: CMake embeds everything under `web/` into the binary.

To jump straight to a state: `http://localhost:4874/?scenario=rocm-missing`. The names are in `SCENARIOS` in
`mock-backend.mjs`. All models, speeds and hardware readings are invented.

## Rules for a design that can ship

- Only `index.html`, `style.css`, `app.js`, `tooltips.js` and `favicon.svg` are served, as in the real exe.
  `tooltips.js` and `favicon.svg` fall back to the ones in `../web`.
- No network requests except `/api/*`: the launcher has to work offline, so no CDNs or web fonts.
- It runs in WebView2 on Windows and WebKitGTK on Linux. Chromium-only CSS needs a fallback.
- The window opens at 1048 × 880 and can shrink to 980 × 640.
