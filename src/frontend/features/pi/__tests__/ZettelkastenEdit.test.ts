/** Only files that lie in the zettelkasten as notes get a link to the note. */
import { expect, it } from "vitest"
import { noteNameAt } from "../ZettelkastenEdit"

it.each([
  ["$ZK_ROOT/databases/raft.md", "raft"], ["${ZK_ROOT}/raft.md", "raft"], ["/home/me/zettelkasten/math/groups.md", "groups"],
  ["/home/me/git/app/README.md", null], ["$ZK_ROOT/imgs/sine.png", null], ["$ZK_ROOT/.trash/raft.md", null], [undefined, null],
])("%s names %s", (path, name) => expect(noteNameAt(path)).toBe(name))
