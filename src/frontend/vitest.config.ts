// Vitest for the frontend: jsdom, the test setup, and the same path aliases as tsconfig.json (`@/`, the in-repo packages).
// - `agent-factory/*` are the installed factory release's two answer files via the `.factory-release` link
//   (deploy/lib.sh link_factory_release), as in tsconfig.json; the release's own tests are no tests of the frontend
import { defineConfig } from "vitest/config"
import react from "@vitejs/plugin-react"
import path from "node:path"

export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./vitest.setup.ts"],
    include: ["**/__tests__/**/*.test.{ts,tsx}"],
    exclude: ["node_modules", ".next", ".factory-release"],
  },
  resolve: {
    alias: [
      { find: /^deepfocus-ambient$/, replacement: path.resolve(__dirname, "packages/deepfocus-ambient/src/index.ts") },
      { find: /^@gigachad\/chat-ui$/, replacement: path.resolve(__dirname, "packages/chat-ui/src/index.ts") },
      { find: /^@gigachad\/chat-ui\//, replacement: `${path.resolve(__dirname, "packages/chat-ui/src")}/` },
      { find: /^agent-factory\/answers$/, replacement: path.resolve(__dirname, ".factory-release/src/answers.ts") },
      { find: /^agent-factory\/answer-samples$/, replacement: path.resolve(__dirname, ".factory-release/src/answer-samples.ts") },
      { find: /^@\//, replacement: `${path.resolve(__dirname)}/` },
    ],
  },
})
