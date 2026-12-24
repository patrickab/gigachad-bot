// Vitest for the frontend: jsdom, the test setup, and the same path aliases as tsconfig.json (`@/`, the in-repo packages).
// - `agent-factory/*` are the committed copies of the factory release's two answer files in lib/factory-answers
//   (scripts/sync-factory-answers.sh), as in tsconfig.json
import { defineConfig } from "vitest/config"
import react from "@vitejs/plugin-react"
import path from "node:path"

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    globals: true,
    // Slow on a loaded machine is not failing; longer than a wait inside a test (vitest.setup.ts)
    testTimeout: 15_000,
    setupFiles: ["./vitest.setup.ts"],
    include: ["**/__tests__/**/*.test.{ts,tsx}"],
    exclude: ["node_modules", ".next"],
  },
  resolve: {
    alias: [
      { find: /^deepfocus-ambient$/, replacement: path.resolve(__dirname, "packages/deepfocus-ambient/src/index.ts") },
      { find: /^@gigachad\/chat-ui$/, replacement: path.resolve(__dirname, "packages/chat-ui/src/index.ts") },
      { find: /^@gigachad\/chat-ui\//, replacement: `${path.resolve(__dirname, "packages/chat-ui/src")}/` },
      { find: /^agent-factory\/answers$/, replacement: path.resolve(__dirname, "lib/factory-answers/answers.ts") },
      { find: /^agent-factory\/answer-samples$/, replacement: path.resolve(__dirname, "lib/factory-answers/answer-samples.ts") },
      { find: /^@\//, replacement: `${path.resolve(__dirname)}/` },
    ],
  },
})
