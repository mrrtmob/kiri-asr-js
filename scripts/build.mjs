// Builds dist/: the ES modules with type declarations (tsc), and dist/browser/: one file
// for the page, one for the worker, and onnxruntime-web's WASM files next to them (esbuild).
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, rmSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const bin = (name) => join(root, "node_modules", ".bin", name);

rmSync(join(root, "dist"), { recursive: true, force: true });
execFileSync(bin("tsc"), ["-p", join(root, "tsconfig.json")], { stdio: "inherit" });

const out = join(root, "dist", "browser");
await build({
  absWorkingDir: root,
  entryPoints: { "kiri-asr": "src/index.ts", worker: "src/worker.ts" },
  outdir: out,
  bundle: true,
  format: "esm",
  platform: "browser",
  target: "es2022",
  minify: true,
  sourcemap: true,
  legalComments: "none",
  logLevel: "warning",
});

// onnxruntime-web fetches these at run time from the folder its script is in
const ort = join(root, "node_modules", "onnxruntime-web", "dist");
mkdirSync(out, { recursive: true });
for (const f of ["ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) copyFileSync(join(ort, f), join(out, f));
// the Khmer word splitter fetches its data from the folder its script is in
for (const to of [join(root, "dist"), out]) copyFileSync(join(root, "src", "khmer_words.json.gz"), join(to, "khmer_words.json.gz"));

for (const f of ["kiri-asr.js", "worker.js", "khmer_words.json.gz", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]) {
  console.log(`dist/browser/${f}`.padEnd(46), `${(statSync(join(out, f)).size / 1024).toFixed(1)} kB`);
}
