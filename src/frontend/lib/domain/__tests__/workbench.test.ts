import { expect, it } from "vitest"
import { relocatedProjectPath } from "../workbench"

it("names the files and the workbench folder of a renamed project anew, no other path", () => {
  const relocated = (path: string) => relocatedProjectPath(path, "frogs", "toads")
  expect(relocated("/data/workbench/latex/frogs")).toBe("/data/workbench/latex/toads")
  expect(relocated("/data/workbench/markdown/frogs/notes/a.md")).toBe("/data/workbench/markdown/toads/notes/a.md")
  expect(relocated("project/frogs/document/a.pdf")).toBe("project/toads/document/a.pdf")
  expect(relocated("/home/me/frogs/a.md")).toBe("/home/me/frogs/a.md")
})
