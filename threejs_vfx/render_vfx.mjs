#!/usr/bin/env node
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function findChromium() {
  if (process.env.CHROME_PATH && fs.existsSync(process.env.CHROME_PATH)) {
    return process.env.CHROME_PATH;
  }
  const cacheDir = path.join(process.env.HOME || '/root', '.cache', 'ms-playwright');
  if (fs.existsSync(cacheDir)) {
    for (const entry of fs.readdirSync(cacheDir)) {
      if (entry.startsWith('chromium-')) {
        const p = path.join(cacheDir, entry, 'chrome-linux64', 'chrome');
        if (fs.existsSync(p)) return p;
      }
      if (entry.startsWith('chromium_headless_shell-')) {
        const p = path.join(cacheDir, entry, 'chrome-headless-shell-linux64', 'chrome-headless-shell');
        if (fs.existsSync(p)) return p;
      }
    }
  }
  for (const sys of ['/usr/bin/chromium', '/usr/bin/chromium-browser', '/usr/bin/google-chrome']) {
    if (fs.existsSync(sys)) return sys;
  }
  return undefined;
}

function parseArgs() {
  const args = process.argv.slice(2);
  const opts = { resX: 1280, resY: 720, frames: null, startFrame: 0, endFrame: -1, color: 'violet', noHands: false };
  for (let i = 0; i < args.length; i++) {
    const k = args[i];
    if (k === '--plan') opts.plan = args[++i];
    else if (k === '--out-dir') opts.outDir = args[++i];
    else if (k === '--res-x') opts.resX = parseInt(args[++i], 10);
    else if (k === '--res-y') opts.resY = parseInt(args[++i], 10);
    else if (k === '--frames') opts.frames = args[++i].split(',').map((s) => parseInt(s.trim(), 10));
    else if (k === '--start-frame') opts.startFrame = parseInt(args[++i], 10);
    else if (k === '--end-frame') opts.endFrame = parseInt(args[++i], 10);
    else if (k === '--color') opts.color = args[++i];
    else if (k === '--no-hands') opts.noHands = true;
  }
  if (!opts.plan || !opts.outDir) {
    throw new Error('Usage: node render_vfx.mjs --plan <json> --out-dir <dir> [--res-x 1280 --res-y 720]');
  }
  return opts;
}

function startStaticServer(rootDir) {
  const mime = { '.html': 'text/html', '.js': 'application/javascript', '.mjs': 'application/javascript', '.json': 'application/json' };
  const server = http.createServer((req, res) => {
    const cleanUrl = (req.url || '/').split('?')[0];
    const rel = cleanUrl === '/' ? 'vfx.html' : cleanUrl.replace(/^\/+/, '');
    const filePath = path.join(rootDir, rel);
    if (!filePath.startsWith(rootDir) || !fs.existsSync(filePath)) {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
    res.writeHead(200, { 'Content-Type': mime[path.extname(filePath)] || 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function main() {
  const opts = parseArgs();
  const plan = JSON.parse(fs.readFileSync(opts.plan, 'utf-8'));
  fs.mkdirSync(opts.outDir, { recursive: true });

  const server = await startStaticServer(__dirname);
  const { port } = server.address();
  const execPath = findChromium();

  const browser = await chromium.launch({
    executablePath: execPath,
    headless: true,
    args: [
      '--no-sandbox',
      '--disable-dev-shm-usage',
      '--use-gl=angle',
      '--use-angle=swiftshader',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
    ],
  });

  try {
    const page = await browser.newPage({ viewport: { width: opts.resX, height: opts.resY } });
    await page.goto(`http://127.0.0.1:${port}/vfx.html`, { waitUntil: 'networkidle' });
    const meta = await page.evaluate(
      ({ plan, width, height, color, noHands }) => window.initVFX(plan, width, height, 2.4, color, noHands),
      { plan, width: opts.resX, height: opts.resY, color: opts.color, noHands: opts.noHands }
    );
    console.log(`Three.js VFX initialized (${opts.resX}x${opts.resY}, hitY=${meta.hitY.toFixed(1)})`);

    const endF = opts.endFrame >= 0 ? opts.endFrame : plan.n_frames - 1;
    const frameList = opts.frames || Array.from({ length: endF - opts.startFrame + 1 }, (_, i) => opts.startFrame + i);

    for (const f of frameList) {
      const t = f / plan.fps;
      const dataUrl = await page.evaluate((timeSec) => window.renderVFXFrame(timeSec), t);
      const base64 = dataUrl.split(',')[1];
      const outFile = path.join(opts.outDir, `vfx_${String(f).padStart(5, '0')}.png`);
      fs.writeFileSync(outFile, Buffer.from(base64, 'base64'));
    }
    console.log(`Rendered ${frameList.length} Three.js VFX frames -> ${opts.outDir}`);
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
