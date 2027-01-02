// @vitest-environment node
// The system's status bar icons are white, so the light theme keeps a dark strip under them.
import { readFileSync } from "node:fs"
import path from "node:path"
import { expect, it } from "vitest"

it("paints the status bar area dark in the light theme", () => {
  const globals = readFileSync(path.resolve(__dirname, "../app/globals.css"), "utf8")

  const strip = globals.match(/\.light body::before \{[^}]*\}/)?.[0]

  expect(strip).toContain("position: fixed;")
  expect(strip).toContain("height: env(safe-area-inset-top);")
  expect(strip).toContain("background: var(--gc-dark-paper);")
})
