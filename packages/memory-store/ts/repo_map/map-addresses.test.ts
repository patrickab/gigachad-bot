/** Tests of turning full paths and folder IDs into paths of one tree, on temporary repositories. */
import { createHash } from "node:crypto";
import { afterEach, describe, expect, test } from "bun:test";
import { rmSync } from "node:fs";
import { join } from "node:path";
import { resolveMapAddresses } from "./map-addresses.ts";
import { cleanUpTestWorld, commitAll, createCommittedRepository, git, writeRepositoryFile } from "./module-map/test-support.ts";

afterEach(cleanUpTestWorld);

const hashOf = (directory: string): string => createHash("sha256").update(directory).digest("hex");
const idOf = (directory: string, length = 8): string => hashOf(directory).slice(0, length);

/** Two paths `<parent>/<number>` that share an ID, sorted, and that ID. */
function findDirectoriesSharingId(parent: string): { directories: [string, string]; id: string } {
  const directoryById = new Map<string, string>();
  for (let index = 0; ; index++) {
    const directory = `${parent}/${index}`;
    const id = idOf(directory, 4);
    const earlierDirectory = directoryById.get(id);
    if (earlierDirectory !== undefined) return { directories: [earlierDirectory, directory].sort() as [string, string], id };
    directoryById.set(id, directory);
  }
}

describe("an address of the tree", () => {
  const files = { "root.ts": "root\n", "src/pi/index.ts": "index\n", "src/pi/index.test.ts": "test\n", "src/other.ts": "other\n" };

  test.each([
    ["a file", "src/pi/index.ts", "src/pi/index.ts"],
    ["a file the map leaves out", "src/pi/index.test.ts", "src/pi/index.test.ts"],
    ["a directory", "src/pi", "src/pi"],
    ["a directory with a slash", "src/pi/", "src/pi"],
    ["the root", "", ""],
    ["the root's ID", idOf(""), ""],
    ["an ID", idOf("src/pi"), "src/pi"],
    ["an ID with a slash", `${idOf("src/pi")}/`, "src/pi"],
    ["a short ID", idOf("src/pi", 3), "src/pi"],
    ["the whole hash", hashOf("src/pi"), "src/pi"],
    ["an ID with a file name", `${idOf("src/pi")}/index.ts`, "src/pi/index.ts"],
    ["the root's ID with a file name", `${idOf("")}/root.ts`, "root.ts"],
  ])("%s is found", async (_case, address, path) => {
    const { repositoryDir, commit } = createCommittedRepository(files);

    expect(await resolveMapAddresses(repositoryDir, [address])).toEqual([{ address, state: "found", path }]);
    expect(await resolveMapAddresses(join(repositoryDir, "src"), [address], { commit })).toEqual([{ address, state: "found", path }]);
  });

  test.each([
    ["a missing path", "src/missing.ts"],
    ["an ID of no directory", idOf("never/existed")],
    ["a missing file name", `${idOf("src/pi")}/missing.ts`],
    ["a path below an ID's subfolder", `${idOf("src")}/pi/index.ts`],
    ["a path without an ID before its slash", "/index.ts"],
  ])("%s is unknown", async (_case, address) => {
    const { repositoryDir } = createCommittedRepository(files);

    expect(await resolveMapAddresses(repositoryDir, [address])).toEqual([{ address, state: "unknown" }]);
  });
});

test("a folder whose name is another folder's ID is found by its path", async () => {
  const nameLikeId = idOf("src");
  const { repositoryDir } = createCommittedRepository({ "src/a.ts": "a\n", [`${nameLikeId}/b.ts`]: "b\n" });

  expect(await resolveMapAddresses(repositoryDir, [nameLikeId, `${nameLikeId}/a.ts`])).toEqual([
    { address: nameLikeId, state: "found", path: nameLikeId },
    { address: `${nameLikeId}/a.ts`, state: "found", path: "src/a.ts" },
  ]);
});

test("an ID of several directories of the tree is ambiguous, also when only one holds the file", async () => {
  const { directories, id } = findDirectoriesSharingId("src");
  const { repositoryDir } = createCommittedRepository({ [`${directories[0]}/a.ts`]: "a\n", [`${directories[1]}/b.ts`]: "b\n" });

  expect(await resolveMapAddresses(repositoryDir, [id, `${id}/a.ts`])).toEqual([
    { address: id, state: "ambiguous", candidates: directories },
    { address: `${id}/a.ts`, state: "ambiguous", candidates: directories },
  ]);
});

test("an ID of several directories of the history is ambiguous until the tree holds one of them", async () => {
  const { directories, id } = findDirectoriesSharingId("src");
  const { repositoryDir } = createCommittedRepository({ [`${directories[0]}/a.ts`]: "a\n", [`${directories[1]}/b.ts`]: "b\n", "c.ts": "c\n" });
  rmSync(join(repositoryDir, "src"), { recursive: true });
  commitAll(repositoryDir, "delete both");
  const afterDeletion = await resolveMapAddresses(repositoryDir, [id]);
  writeRepositoryFile(repositoryDir, `${directories[1]}/new.ts`, "new\n");
  commitAll(repositoryDir, "create one again");

  expect(afterDeletion).toEqual([{ address: id, state: "ambiguous", candidates: directories }]);
  expect(await resolveMapAddresses(repositoryDir, [id])).toEqual([{ address: id, state: "found", path: directories[1] }]);
});

test("the ID of a gone folder answers where its files went, in the order of the addresses", async () => {
  const { repositoryDir, commit } = createCommittedRepository({ "old/a.ts": "content of a\n", "deleted/b.ts": "content of b\n", "c.ts": "c\n" });
  git(repositoryDir, "mv", "old", "new");
  rmSync(join(repositoryDir, "deleted"), { recursive: true });
  commitAll(repositoryDir, "move and delete");
  const [oldId, deletedId] = [idOf("old"), idOf("deleted")];

  expect(await resolveMapAddresses(repositoryDir, [`${oldId}/a.ts`, "c.ts", deletedId, oldId, "old"])).toEqual([
    { address: `${oldId}/a.ts`, state: "moved", from: "old", to: ["new"] },
    { address: "c.ts", state: "found", path: "c.ts" },
    { address: deletedId, state: "moved", from: "deleted", to: [] },
    { address: oldId, state: "moved", from: "old", to: ["new"] },
    { address: "old", state: "unknown" },
  ]);
  expect(await resolveMapAddresses(repositoryDir, [oldId], { commit })).toEqual([{ address: oldId, state: "found", path: "old" }]);
});
