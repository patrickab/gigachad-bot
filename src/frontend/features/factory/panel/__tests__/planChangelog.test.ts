// @vitest-environment node
import { expect, it } from "vitest"
import { changelogOfPlan } from "../planChangelog"

const CHANGELOG = `# 2027-01-01

## feat(ui): Canvases open at once

*Brainstorm plan canvas-speed · \`abc1234\`*

- Opening is faster

### Details

More on it

## fix(ui): Another plan

*Brainstorm plan canvas-speed-2 · \`def\`*

- Not this one

# 2026-12-31

## Drawing keeps up

*Brainstorm plan canvas-speed · \`9876543\`*

## fix: By a session that names canvas-speed

*Interactive session · \`aaa\`*
`

it("finds the entries of one plan by its exact name, without date, source line and title prefix", () => {
  expect(changelogOfPlan(CHANGELOG, "canvas-speed")).toEqual([
    { title: "Canvases open at once", text: "- Opening is faster\n\n### Details\n\nMore on it" },
    { title: "Drawing keeps up", text: "" },
  ])
})

it("finds none for a plan the changelog does not know", () => {
  expect(changelogOfPlan(CHANGELOG, "canvas")).toEqual([])
  expect(changelogOfPlan("", "canvas-speed")).toEqual([])
})
