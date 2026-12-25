// Vitest for the frontend: jsdom, the test setup, and the same path aliases as tsconfig.json (`@/`, the in-repo packages).
// - `agent-factory/*` are the committed copies of packages/agent-factory's published modules in
//   lib/factory-answers (scripts/sync-factory-answers.sh), as in tsconfig.json
// - Every test file gets a worker of its own, which loads jsdom and the packages anew: Node keeps their compiled code in
//   node_modules/.cache/vitest-compile. It holds no transformed source of the app, and Node checks each entry against the
//   file it was compiled from. Only with processes as workers: threads that write to the cache hang when they end
// - Hands the tests the local dev backend's address of deploy/addresses.json, as next.config.mjs does in the app
import { defineConfig } from "vitest/config"
import react from "@vitejs/plugin-react"
import path from "node:path"
import addresses from "../../deploy/addresses.json"

const localBackend = addresses.development.backend

// The workers inherit it
process.env.NODE_COMPILE_CACHE ??= path.resolve(__dirname, "node_modules/.cache/vitest-compile")

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    globals: true,
    env: { LOCAL_BACKEND_API_BASE: `http://${localBackend.host}:${localBackend.port}/api` },
    // Slow on a loaded machine is not failing; longer than a wait inside a test (vitest.setup.ts)
    testTimeout: 15_000,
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
