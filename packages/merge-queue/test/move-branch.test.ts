import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { moveBranch, replaceHead, type MoveResult } from "../src/index.ts";
import { commands, git, Repository } from "./repository-kit.ts";

const LINES = "1\n2\n3\n4\n5\n";

let repository: Repository;
let landingCommit: string;
let before: string;

beforeEach(() => {
  repository = new Repository({ "lines.txt": LINES, "notes.txt": "notes\n" });
  const feature = repository.addWorktree("feature");
  landingCommit = repository.commit(feature, { "lines.txt": "landed\n2\n3\n4\n5\n", "new.txt": "new\n" });
  before = git(repository.primary, "rev-parse", "main");
});

afterEach(() => repository.remove());

const move = (branch: string, tip: string): Promise<MoveResult> =>
  moveBranch({ ...commands, cwd: repository.primary, branch, commit: landingCommit, before: tip, name: "feature" });

const state = (checkout: string) => ({
  head: git(checkout, "rev-parse", "HEAD"),
  status: git(checkout, "status", "--porcelain"),
  stashes: git(checkout, "stash", "list"),
  lines: repository.read(checkout, "lines.txt"),
});

/** Makes git refuse to set HEAD or a branch back to `before`. */
const refuseGoingBack = () => {
  const hook = `#!/bin/sh
[ "$1" = prepared ] || exit 0
while read -r old new ref; do [ "$new" = ${before} ] && [ "$ref" != ORIG_HEAD ] && exit 1; done
exit 0
`;
  writeFileSync(join(repository.primary, ".git/hooks/reference-transaction"), hook, { mode: 0o755 });
};

const TARGETS = {
  primary: () => {
    git(repository.primary, "switch", "--quiet", "-c", "target");
    return repository.primary;
  },
  worktree: () => repository.addWorktree("target"),
};

describe("moveBranch", () => {
  test.each(["primary", "worktree"] as const)("moves a branch checked out in the %s, keeping its uncommitted changes", async (place) => {
    const checkout = TARGETS[place]();
    repository.write(checkout, { "lines.txt": "1\n2\n3\n4\nuncommitted\n", "notes.txt": "uncommitted\n" });

    expect(await move("target", before)).toEqual({ kind: "moved", before, checkedOutIn: place });

    expect(git(checkout, "rev-parse", "HEAD", "target")).toBe(`${landingCommit}\n${landingCommit}`);
    expect(repository.read(checkout, "lines.txt")).toBe("landed\n2\n3\n4\nuncommitted\n");
    expect(repository.read(checkout, "notes.txt")).toBe("uncommitted\n");
    expect(repository.read(checkout, "new.txt")).toBe("new\n");
    expect(git(checkout, "stash", "list")).toBe("");
  });

  test("moves a branch checked out nowhere", async () => {
    git(repository.primary, "branch", "target");

    expect(await move("target", before)).toEqual({ kind: "moved", before, checkedOutIn: "none" });

    expect(git(repository.primary, "rev-parse", "target")).toBe(landingCommit);
    expect(git(repository.primary, "rev-parse", "main")).toBe(before);
  });

  test("answers target_moved for a branch that moved past the commit", async () => {
    repository.commit(repository.primary, { "notes.txt": "another landing\n" });
    const unmoved = state(repository.primary);

    expect((await move("main", before)).kind).toBe("target_moved");

    expect(state(repository.primary)).toEqual(unmoved);
  });

  test("answers checkout_collides with the files where uncommitted changes conflict", async () => {
    repository.write(repository.primary, { "lines.txt": "user\n2\n3\n4\n5\n", "notes.txt": "unstaged\n" });
    git(repository.primary, "add", "lines.txt");
    const unmoved = state(repository.primary);

    const result = await move("main", before);

    expect(result).toMatchObject({ kind: "checkout_collides", files: ["lines.txt"] });
    expect(result.kind === "checkout_collides" && result.output).not.toContain("\0");
    expect(state(repository.primary)).toEqual(unmoved);
    expect(repository.read(repository.primary, "notes.txt")).toBe("unstaged\n");
  });

  test("names the stash when the checkout cannot be put back after a conflict", async () => {
    repository.write(repository.primary, { "lines.txt": "user\n2\n3\n4\n5\n" });
    refuseGoingBack();

    const result = await move("main", before);

    expect(result.kind).toBe("refused");
    const output = result.kind === "refused" ? result.output : "";
    for (const named of [repository.primary, before, "git's stash"]) expect(output).toContain(named);
    expect(git(repository.primary, "stash", "list")).not.toBe("");
  });

  test("refuses over a colliding untracked file", async () => {
    repository.write(repository.primary, { "new.txt": "untracked\n" });
    const unmoved = state(repository.primary);

    expect((await move("main", before)).kind).toBe("refused");

    expect(state(repository.primary)).toEqual(unmoved);
    expect(repository.read(repository.primary, "new.txt")).toBe("untracked\n");
  });
});

describe("replaceHead", () => {
  const replace = (from: string) => replaceHead({ ...commands, cwd: repository.primary, from, to: landingCommit });

  test("replaces HEAD from the named commit, keeping uncommitted changes", async () => {
    repository.write(repository.primary, { "notes.txt": "uncommitted\n" });

    expect(await replace(before)).toEqual({ kind: "replaced" });

    expect(git(repository.primary, "rev-parse", "HEAD")).toBe(landingCommit);
    expect(repository.read(repository.primary, "new.txt")).toBe("new\n");
    expect(git(repository.primary, "status", "--porcelain")).toBe("M notes.txt");
  });

  test("names the checkout when HEAD cannot be put back", async () => {
    repository.write(repository.primary, { "lines.txt": "uncommitted\n" });
    refuseGoingBack();

    const result = await replace(before);

    expect(result.kind).toBe("refused");
    const output = result.kind === "refused" ? result.output : "";
    for (const named of [repository.primary, before, "uncommitted changes"]) expect(output).toContain(named);
    expect(git(repository.primary, "rev-parse", "HEAD")).toBe(landingCommit);
  });

  test("refuses when HEAD is not at the named commit", async () => {
    repository.commit(repository.primary, { "notes.txt": "arrived since\n" });
    const unmoved = state(repository.primary);

    expect((await replace(before)).kind).toBe("refused");

    expect(state(repository.primary)).toEqual(unmoved);
  });

  test("refuses over uncommitted changes in the way", async () => {
    repository.write(repository.primary, { "lines.txt": "uncommitted\n" });
    const unmoved = state(repository.primary);

    expect((await replace(before)).kind).toBe("refused");

    expect(state(repository.primary)).toEqual(unmoved);
  });
});
