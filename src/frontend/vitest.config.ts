// Vitest for the frontend: jsdom, the test setup, and the same path aliases as tsconfig.json (`@/`, the in-repo packages).
// - `agent-factory/*` are the committed copies of packages/agent-factory's published modules in
//   lib/factory-answers (scripts/sync-factory-answers.sh), as in tsconfig.json
// - The test files share the workers, which load jsdom and the packages once; vitest.runner.ts keeps the files apart. With a
//   worker per file (`--isolate`) the suite takes three times the CPU: only to tell whether a failure comes from sharing
// - Node keeps the packages' compiled code in node_modules/.cache/vitest-compile. It holds no transformed source of the app,
//   and Node checks each entry against the file it was compiled from. Only with processes as workers: threads that write to
//   the cache hang when they end
// - Hands the tests the local dev backend's address of deploy/addresses.json, as next.config.mjs does in the app
import { defineConfig } from "vitest/config"
import react from "@vitejs/plugin-react"
import path from "node:path"
import { readFileSync } from "node:fs"
import { BaseSequencer, type TestSpecification } from "vitest/node"
import addresses from "../../deploy/addresses.json"

const localBackend = addresses.development.backend

// The workers inherit it
process.env.NODE_COMPILE_CACHE ??= path.resolve(__dirname, "node_modules/.cache/vitest-compile")

/** Files of one environment in a row: a worker is kept only for a next file of the same environment. */
class ByEnvironment extends BaseSequencer {
  override async sort(files: TestSpecification[]) {
    const inNode = new Set(files.filter((file) => readFileSync(file.moduleId, "utf8").includes("@vitest-environment node")))
    const sorted = await super.sort(files)
    return [...sorted.filter((file) => !inNode.has(file)), ...sorted.filter((file) => inNode.has(file))]
  }
}

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    globals: true,
    env: { LOCAL_BACKEND_API_BASE: `http://${localBackend.host}:${localBackend.port}/api` },
    // Slow on a loaded machine is not failing; longer than a wait inside a test (vitest.setup.ts)
    testTimeout: 15_000,
    isolate: false,
    runner: "./vitest.runner.ts",
    sequence: { sequencer: ByEnvironment },
    setupFiles: ["./vitest.setup.ts"],
    include: ["**/__tests__/**/*.test.{ts,tsx}"],
    exclude: ["node_modules", ".next"],
  },
  resolve: {
    alias: [
      // The bundled CommonJS build: Node loads the ES build's several hundred files again for every test file
      { find: /^framer-motion$/, replacement: path.resolve(__dirname, "node_modules/framer-motion/dist/cjs/index.js") },
      { find: /^deepfocus-ambient$/, replacement: path.resolve(__dirname, "packages/deepfocus-ambient/src/index.ts") },
      { find: /^@gigachad\/chat-ui$/, replacement: path.resolve(__dirname, "packages/chat-ui/src/index.ts") },
      { find: /^@gigachad\/chat-ui\//, replacement: `${path.resolve(__dirname, "packages/chat-ui/src")}/` },
      { find: /^agent-factory\/answers$/, replacement: path.resolve(__dirname, "lib/factory-answers/answers.ts") },
      { find: /^agent-factory\/answer-samples$/, replacement: path.resolve(__dirname, "lib/factory-answers/answer-samples.ts") },
      { find: /^agent-factory\/detail-text$/, replacement: path.resolve(__dirname, "lib/factory-answers/detail-text.ts") },
      { find: /^@\//, replacement: `${path.resolve(__dirname)}/` },
    ],
  },
})
