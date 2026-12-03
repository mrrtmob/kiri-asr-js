import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    environment: "node",
    testTimeout: 600_000,
    hookTimeout: 600_000,
    // the model tests each load the 90 MB encoder into WASM: one file at a time is enough
    fileParallelism: false,
  },
});
