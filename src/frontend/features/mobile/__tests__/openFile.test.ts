// Where the phone's files channel opens a file: each kind in the viewer that shows it, never a canvas or diagram as source.
// @vitest-environment node
import { expect, it } from "vitest"
import { openFileHref } from "../files/FileBrowser"
import { canvasHref, diskFileHref, documentHref, fileHref } from "../routes"

it.each([
  ["project/p/document/board.canvas", canvasHref],
  ["graph/shop/backend/api.c4", (path: string) => fileHref("architecture", path)],
  ["/work/main.tex", documentHref],
  ["/work/app.py", diskFileHref],
])("opens %s in its viewer", (path, hrefOf) => {
  expect(openFileHref(path)).toBe(hrefOf(path))
})
