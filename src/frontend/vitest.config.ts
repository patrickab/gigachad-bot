// Vitest for the frontend: jsdom, the shared test setup and the path aliases of tsconfig.json.
// Test files share workers; pass `--isolate` only to tell whether a failure comes from sharing.
import { defineConfig } from "vitest/config"
import react from "@vitejs/plugin-react"
import path from "node:path"
import { readFileSync } from "node:fs"
import { BaseSequencer, type TestSpecification } from "vitest/node"
import addresses from "../../deploy/addresses.json"

const localBackend = addresses.development.backend

// Keeps the packages' compiled code; the workers inherit it. They must stay processes: threads writing to this cache hang when they end.
process.env.NODE_COMPILE_CACHE ??= path.resolve(__dirname, "node_modules/.cache/vitest-compile")

// A worker is kept only for a next file of the same environment.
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
      // The bundled build: Node would load the ES build's many files again for every test file
      { find: /^framer-motion$/, replacement: path.resolve(__dirname, "node_modules/framer-motion/dist/cjs/index.js") },
      { find: /^deepfocus-ambient$/, replacement: path.resolve(__dirname, "packages/deepfocus-ambient/src/index.ts") },
      { find: /^@gigachad\/chat-ui$/, replacement: path.resolve(__dirname, "packages/chat-ui/src/index.ts") },
      { find: /^@gigachad\/chat-ui\//, replacement: `${path.resolve(__dirname, "packages/chat-ui/src")}/` },
      // The committed copies of packages/agent-factory's modules (scripts/sync-factory-answers.sh)
      { find: /^agent-factory\/answers$/, replacement: path.resolve(__dirname, "lib/factory-answers/answers.ts") },
      { find: /^agent-factory\/answer-samples$/, replacement: path.resolve(__dirname, "lib/factory-answers/answer-samples.ts") },
      { find: /^agent-factory\/detail-text$/, replacement: path.resolve(__dirname, "lib/factory-answers/detail-text.ts") },
      { find: /^@\//, replacement: `${path.resolve(__dirname)}/` },
    ],
  },
})
