// @vitest-environment node
// Controls revealed on hover stay visible where no mouse exists.
import { readdirSync, readFileSync } from "node:fs"
import path from "node:path"
import { compile } from "tailwindcss"
import { expect, it } from "vitest"

const FRONTEND = path.resolve(__dirname, "..")
const SOURCE_DIRECTORIES = ["app", "components", "features", "packages/chat-ui/src"]
const EXCEPTIONS = [
  // Scrollbar, drag handles and a gap marker: no buttons
  "components/ui/SidePanel.tsx",
  "features/editor/canvas/CanvasTextNote.tsx",
  "features/latex/LatexPdfPane.tsx",
  // Shows and widens its actions for a coarse pointer
  "features/factory/panel/BrainstormRecords.tsx",
]

const HIDES_ALWAYS = /(?<![\w:-])opacity-0(?![\w-])/
const REVEALS_ON_HOVER = /(?<![\w-])(group-)?hover(\/[\w-]+)?:opacity-100/

it("hides a hover-revealed control only where a pointer can hover", async () => {
  const globals = readFileSync(path.join(FRONTEND, "app/globals.css"), "utf8")
  const utility = globals.match(/@utility hidden-until-hover \{[\s\S]*?\n\}/)?.[0]
  const compiler = await compile(`@tailwind utilities; ${utility}`)

  const css = compiler.build(["hidden-until-hover"]).replace(/\/\*.*?\*\//g, "").replace(/\s+/g, " ").trim()

  expect(css).toBe("@media (hover: hover) { .hidden-until-hover { opacity: 0; } }")
})

it("leaves no hover-revealed button hidden on a touch screen", () => {
  const files = SOURCE_DIRECTORIES.flatMap((directory) =>
    readdirSync(path.join(FRONTEND, directory), { recursive: true, encoding: "utf8" })
      .filter((file) => file.endsWith(".tsx") && !file.includes("__tests__"))
      .map((file) => `${directory}/${file}`))

  const offenders = files.filter((file) => !EXCEPTIONS.includes(file) && readFileSync(path.join(FRONTEND, file), "utf8")
    .split("\n")
    .some((line) => HIDES_ALWAYS.test(line) && REVEALS_ON_HOVER.test(line)))

  expect(offenders).toEqual([])
})
