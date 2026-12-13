// Save still frames at given times for review.  Usage: node stills.mjs <outDir> 1.0 3.2 ...
import { existsSync, mkdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import puppeteer from "puppeteer-core";

const here = path.dirname(fileURLToPath(import.meta.url));
const [outDir, ...times] = process.argv.slice(2);
mkdirSync(outDir, { recursive: true });
const executablePath = process.env.CHROME || ["C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"].find((p) => existsSync(p));
const browser = await puppeteer.launch({ executablePath, headless: true });
const page = await browser.newPage();
await page.setViewport({ width: 1920, height: 1080 });
await page.goto(pathToFileURL(path.join(here, "promo.html")).href + "?record=1", { waitUntil: "networkidle0" });
await page.evaluate(async () => { await window.warmUp(); });
for (const t of times) {
  await page.evaluate((t) => window.render(t), Number(t));
  await page.screenshot({ path: path.join(outDir, `t${String(t).padStart(5, "0")}.jpg`), type: "jpeg", quality: 80 });
}
await browser.close();
console.log("saved", times.length);
