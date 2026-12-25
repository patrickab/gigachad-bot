import { describe, expect, it } from "vitest"
import { parseBranchDiff } from "../branchPatch"

const SMALL = `diff --git a/small.txt b/small.txt
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/small.txt
@@ -0,0 +1 @@
+hi
`

describe("parseBranchDiff", () => {
  it("marks a file the diff leaves out as too large and gives it its real status", () => {
    const files = parseBranchDiff({
      diff: SMALL,
      files: [{ path: "large.txt", added: 300000, removed: 0 }, { path: "small.txt", added: 1, removed: 0 }],
      omitted: [{ path: "large.txt", status: "added" }],
    })

    expect(files.map((file) => [file.path, file.status, file.isTooLarge, file.patch.lines === null])).toEqual([
      ["large.txt", "added", true, true],
      ["small.txt", "added", false, false],
    ])
  })
})
