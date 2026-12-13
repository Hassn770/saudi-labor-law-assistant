// Record promo.html to an MP4, frame by frame.
// Usage:  FFMPEG=<path to ffmpeg> node render.mjs [out.mp4] [fps] [fromSec] [toSec]
// Needs: npm install (puppeteer-core) and Google Chrome or Edge installed.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import puppeteer from "puppeteer-core";

const here = path.dirname(fileURLToPath(import.meta.url));
const out = process.argv[2] || path.join(here, "promo.mp4");
const fps = Number(process.argv[3] || 30);
const from = Number(process.argv[4] || 0);
const ffmpeg = process.env.FFMPEG || "ffmpeg";

const browsers = [
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
];
const executablePath = process.env.CHROME || browsers.find((p) => existsSync(p));
if (!executablePath) throw new Error("Chrome/Edge not found; set CHROME=<path>");

const browser = await puppeteer.launch({ executablePath, headless: true, args: ["--force-color-profile=srgb", "--hide-scrollbars"] });
const page = await browser.newPage();
await page.setViewport({ width: 1920, height: 1080, deviceScaleFactor: 1 });
await page.goto(pathToFileURL(path.join(here, "promo.html")).href + "?record=1", { waitUntil: "networkidle0" });
await page.evaluate(async () => { await window.warmUp(); await Promise.all([...document.images].map((i) => i.decode().catch(() => {}))); });
const duration = Number(process.argv[5] || (await page.evaluate(() => window.DURATION)));
const total = Math.round((duration - from) * fps);

const ff = spawn(ffmpeg, [
  "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(fps), "-i", "-",
  // JPEG frames are full-range; convert to standard TV-range yuv420p so every player shows the right colours.
  "-vf", "scale=out_range=tv,format=yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
  "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-movflags", "+faststart", out,
], { stdio: ["pipe", "inherit", "inherit"] });

for (let i = 0; i < total; i++) {
  const t = from + i / fps;
  await page.evaluate((t) => window.render(t), t);
  const buf = await page.screenshot({ type: "jpeg", quality: 92 });
  if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once("drain", r));
  if (i % fps === 0) process.stdout.write(`\r${Math.round((i / total) * 100)}%  ${t.toFixed(1)}s / ${duration}s`);
}
ff.stdin.end();
await new Promise((r) => ff.on("close", r));
await browser.close();
console.log(`\ndone -> ${out}`);
