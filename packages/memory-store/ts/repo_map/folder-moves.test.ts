/** Tests of where the files of vanished directories lie now and which directory was renamed to which, on the history of temporary repositories. */
import { afterEach, expect, test } from "bun:test";
import { mkdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { readFolderMoves, readFormerDirectories } from "./folder-moves.ts";
import { cleanUpTestWorld, commitAll, createCommittedRepository, git, writeRepositoryFile } from "./module-map/test-support.ts";

afterEach(cleanUpTestWorld);

/** A repository whose files each hold their own path, so that git pairs no two of them by accident. */
function createRepositoryWith(...paths: string[]): string {
  return createCommittedRepository(Object.fromEntries(paths.map((path) => [path, contentOf(path)]))).repositoryDir;
}

const contentOf = (path: string): string => `first line of ${path}\nsecond line of ${path}\n`;

function move(root: string, from: string, to: string): void {
  git(root, "mv", from, to);
  commitAll(root, `move ${from} to ${to}`);
}

const formerDirectoryCases: { name: string; files: string[]; change: (root: string) => void; formers: [string, string[]][] }[] = [
  {
    name: "renamed as a whole after single files had left it",
    files: ["old/a.ts", "old/sub/b.ts", "old/left.ts", "other/kept.ts"],
    change: (root) => {
      move(root, "old/left.ts", "other/left.ts");
      move(root, "old", "new");
    },
    formers: [["new", ["old"]], ["new/sub", ["old/sub"]]],
  },
  {
    name: "renamed twice",
    files: ["first/a.ts", "kept.ts"],
    change: (root) => {
      move(root, "first", "second");
      move(root, "second", "third");
    },
    formers: [["third", ["second", "first"]]],
  },
  {
    name: "renamed out of a parent that held nothing else",
    files: ["a/b/x.ts", "kept.ts"],
    change: (root) => {
      mkdirSync(join(root, "c"));
      move(root, "a/b", "c/d");
    },
    formers: [["c/d", ["a/b"]]],
  },
  {
    name: "split by its last commit",
    files: ["old/a.ts", "old/b.ts", "x/kept.ts", "y/kept.ts"],
    change: (root) => {
      git(root, "mv", "old/a.ts", "x/a.ts");
      move(root, "old/b.ts", "y/b.ts");
    },
    formers: [],
  },
  {
    name: "deleted by its last commit",
    files: ["old/a.ts", "old/b.ts", "x/kept.ts"],
    change: (root) => {
      move(root, "old/a.ts", "x/a.ts");
      rmSync(join(root, "old/b.ts"));
      commitAll(root, "delete the rest");
    },
    formers: [],
  },
  {
    name: "renamed to the same folder as another one",
    files: ["one/a.ts", "two/b.ts", "kept.ts"],
    change: (root) => {
      move(root, "one", "joint");
      move(root, "two/b.ts", "joint/b.ts");
    },
    formers: [],
  },
];

test.each(formerDirectoryCases)("what a folder of the tree was before, for one $name", async ({ files, change, formers }) => {
  const root = createRepositoryWith(...files);
  change(root);

  expect(await readFormerDirectories(root, "HEAD")).toEqual(new Map(formers));
});

test("what a folder was before follows HEAD to a new commit", async () => {
  const root = createRepositoryWith("old/a.ts", "kept.ts");
  expect(await readFormerDirectories(root, "HEAD")).toEqual(new Map());

  move(root, "old", "new");
  const formerDirectories = await readFormerDirectories(root, "HEAD");
  expect(formerDirectories).toEqual(new Map([["new", ["old"]]]));
  // The same object: the history of a commit is read once, however the commit is named
  expect(await readFormerDirectories(root, git(root, "rev-parse", "HEAD"))).toBe(formerDirectories);
});

test("a renamed folder leads to its new path, its subfolders to theirs", async () => {
  const root = createRepositoryWith("old/a.ts", "old/sub/b.ts", "kept.ts");
  move(root, "old", "new");

  expect(await readFolderMoves(root, "HEAD")).toEqual(new Map([["old", ["new"]], ["old/sub", ["new/sub"]]]));
});

test("a folder renamed twice leads from both former paths to the last one", async () => {
  const root = createRepositoryWith("first/a.ts", "kept.ts");
  move(root, "first", "second");
  move(root, "second", "third");

  expect(await readFolderMoves(root, "HEAD")).toEqual(new Map([["first", ["third"]], ["second", ["third"]]]));
});

test("a folder renamed with its parent leads to its place below the new parent, also after an own rename", async () => {
  const root = createRepositoryWith("parent/child/a.ts", "parent/b.ts");
  move(root, "parent/child", "parent/renamed");
  move(root, "parent", "moved");

  expect(await readFolderMoves(root, "HEAD")).toEqual(
    new Map([
      ["parent", ["moved"]],
      ["parent/child", ["moved/renamed"]],
      ["parent/renamed", ["moved/renamed"]],
    ]),
  );
});

test("a folder whose files went to several folders over several commits leads to all of them, sorted", async () => {
  const root = createRepositoryWith("old/a.ts", "old/b.ts", "old/c.ts", "old/d.ts", "x/kept.ts", "y/kept.ts");
  git(root, "mv", "old/a.ts", "y/a.ts");
  move(root, "old/b.ts", "x/b.ts");
  move(root, "old/c.ts", "c.ts");
  rmSync(join(root, "old/d.ts"));
  commitAll(root, "delete the rest");

  expect(await readFolderMoves(root, "HEAD")).toEqual(new Map([["old", ["", "x", "y"]]]));
});

test("a deleted folder leads nowhere, also when it was moved before or an empty file appears elsewhere", async () => {
  const root = createRepositoryWith("old/a.ts", "kept.ts");
  writeRepositoryFile(root, "old/empty.ts", "");
  commitAll(root, "add an empty file");
  move(root, "old", "new");
  rmSync(join(root, "new"), { recursive: true });
  writeRepositoryFile(root, "unrelated/empty.ts", "");
  commitAll(root, "delete");

  expect(await readFolderMoves(root, "HEAD")).toEqual(new Map([["old", []], ["new", []]]));
});

test("a folder moved away and created again is not gone, and moving it again keeps both generations apart", async () => {
  const root = createRepositoryWith("place/a.ts", "kept.ts");
  move(root, "place", "first");
  writeRepositoryFile(root, "place/a.ts", contentOf("the second generation"));
  const recreated = commitAll(root, "create again");
  move(root, "first", "moved");
  move(root, "place", "second");

  expect(await readFolderMoves(root, recreated)).toEqual(new Map());
  expect(await readFolderMoves(root, "HEAD")).toEqual(new Map([["first", ["moved"]], ["place", ["moved", "second"]]]));
});

test("a rename that arrived with a merge counts", async () => {
  const root = createRepositoryWith("old/a.ts", "kept.ts");
  git(root, "checkout", "-q", "-b", "side");
  move(root, "old", "new");
  git(root, "checkout", "-q", "-");
  git(root, "merge", "-q", "--no-ff", "-m", "merge", "side");

  expect(await readFolderMoves(root, "HEAD")).toEqual(new Map([["old", ["new"]]]));
});
