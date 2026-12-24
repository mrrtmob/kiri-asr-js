#!/usr/bin/env node
// A small static server for the demo page. No dependencies.
//
//   node demo/serve.mjs [--port 8791] [--model <folder with the model files>] [--isolated] [--verbose]
//
// It serves the package folder (so /demo/ and /dist/ work) and, if a model folder is given
// (or $KIRI_ASR_MODEL_DIR is set), that folder under /model/. Without one the page uses
// the default model on the Hugging Face Hub. --isolated sends the COOP/COEP headers a page
// needs to run the model on more than one thread.
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : fallback;
};
const port = Number(arg("--port", process.env.PORT ?? "8791"));
const host = arg("--host", "127.0.0.1");
const isolated = args.includes("--isolated");
const verbose = args.includes("--verbose");
const root = dirname(dirname(fileURLToPath(import.meta.url)));
const modelArg = arg("--model", process.env.KIRI_ASR_MODEL_DIR ?? "");
const modelDir = modelArg ? resolve(modelArg) : "";
const isModel = (dir) => existsSync(join(dir, "tokens.txt"));
if (modelDir && ![".", "km", "en", "zh", "vn"].some((name) => isModel(join(modelDir, name)))) {
  console.error(`No tokens.txt in ${modelDir}: is this a model folder, or a folder with km, en, zh, vn in it?`);
  process.exit(1);
}
if (!existsSync(join(root, "dist", "browser", "kiri-asr.js"))) {
  console.error("dist/browser/kiri-asr.js is missing: run `pnpm build` first.");
  process.exit(1);
}

const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8", ".map": "application/json",
  ".wasm": "application/wasm", ".onnx": "application/octet-stream", ".model": "application/octet-stream",
  ".txt": "text/plain; charset=utf-8", ".wav": "audio/wav", ".mp3": "audio/mpeg", ".ogg": "audio/ogg",
  ".flac": "audio/flac", ".svg": "image/svg+xml", ".ts": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8",
};

/** The file a request path stands for, or null if it leaves the folder it belongs to. */
function locate(pathname) {
  const inside = (base, rest) => {
    const file = normalize(join(base, rest));
    return file === base || file.startsWith(base + sep) ? file : null;
  };
  if (modelDir && pathname.startsWith("/model/")) return inside(modelDir, pathname.slice("/model/".length));
  return inside(root, pathname);
}

const server = createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://localhost");
  let pathname;
  try {
    pathname = decodeURIComponent(url.pathname);
  } catch {
    res.writeHead(400).end("Bad request");
    return;
  }
  const headers = { "Cache-Control": "no-cache" };
  if (verbose) res.on("finish", () => console.log(req.method, req.url, res.statusCode));
  if (isolated) {
    headers["Cross-Origin-Opener-Policy"] = "same-origin";
    headers["Cross-Origin-Embedder-Policy"] = "require-corp";
  }
  if (req.method !== "GET" && req.method !== "HEAD") {
    res.writeHead(405, headers).end("Method not allowed");
    return;
  }
  if (pathname === "/") {
    res.writeHead(302, { ...headers, Location: "/demo/" }).end();
    return;
  }
  if (pathname === "/demo/config.json") {
    // tells the page where the model is
    const body = JSON.stringify({ model: modelDir ? "/model/" : null, isolated });
    res.writeHead(200, { ...headers, "Content-Type": TYPES[".json"], "Content-Length": Buffer.byteLength(body) }).end(body);
    return;
  }
  let file = locate(pathname);
  if (file && pathname.endsWith("/")) file = join(file, "index.html");
  let stat = null;
  try {
    stat = file ? statSync(file) : null;
  } catch {
    stat = null;
  }
  if (!file || !stat || !stat.isFile()) {
    res.writeHead(404, { ...headers, "Content-Type": "text/plain; charset=utf-8" }).end("Not found");
    return;
  }
  res.writeHead(200, {
    ...headers,
    "Content-Type": TYPES[extname(file).toLowerCase()] ?? "application/octet-stream",
    "Content-Length": stat.size,
  });
  if (req.method === "HEAD") res.end();
  else createReadStream(file).pipe(res);
});

server.listen(port, host, () => {
  console.log(`Kiri ASR demo: http://localhost:${port}/demo/`);
  console.log(modelDir ? `Model: ${modelDir} (served under /model/)` : "Model: the default one on the Hugging Face Hub");
  if (isolated) console.log("Cross-origin isolation is on: more than one thread can be used.");
});
