/** `moveBranch` and `replaceHead` on real temporary repositories. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { moveBranch, replaceHead, type MoveResult } from "../src/index.ts";
import { commands, git, Repository } from "./repository-kit.ts";

const LINES = "1\n2\n3\n4\n5\n";

let repository: Repository;
/** A branch with one commit on top of `main`, changing `lines.txt` and adding `new.txt`. */
let landing: string;
let before: string;

beforeEach(() => {
  repository = new Repository({ "lines.txt": LINES, "notes.txt": "notes\n" });
  const feature = repository.addWorktree("feature");
  landing = repository.commit(feature, { "lines.txt": "landed\n2\n3\n4\n5\n", "new.txt": "new\n" });
  before = git(repository.primary, "rev-parse", "main");
});

afterEach(() => repository.remove());

const move = (branch: string, tip: string): Promise<MoveResult> =>
  moveBranch({ ...commands, cwd: repository.primary, branch, commit: landing, before: tip, name: "feature" });

/** Everything a move that did not happen must leave as it was. */
const state = (checkout: string) => ({
  head: git(checkout, "rev-parse", "HEAD"),
  status: git(checkout, "status", "--porcelain"),
  stashes: git(checkout, "stash", "list"),
  lines: repository.read(checkout, "lines.txt"),
});

/** The checkout of a new branch `target` at `main`, per place the branch can be checked out. */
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

    expect(git(checkout, "rev-parse", "HEAD", "target")).toBe(`${landing}\n${landing}`);
    expect(repository.read(checkout, "lines.txt")).toBe("landed\n2\n3\n4\nuncommitted\n");
    expect(repository.read(checkout, "notes.txt")).toBe("uncommitted\n");
    expect(repository.read(checkout, "new.txt")).toBe("new\n");
    expect(git(checkout, "stash", "list")).toBe("");
  });

  test("moves a branch checked out nowhere", async () => {
    git(repository.primary, "branch", "target");

    expect(await move("target", before)).toEqual({ kind: "moved", before, checkedOutIn: "none" });

    expect(git(repository.primary, "rev-parse", "target")).toBe(landing);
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

  test("refuses over a colliding untracked file", async () => {
    repository.write(repository.primary, { "new.txt": "untracked\n" });
    const unmoved = state(repository.primary);

    expect((await move("main", before)).kind).toBe("refused");

    expect(state(repository.primary)).toEqual(unmoved);
    expect(repository.read(repository.primary, "new.txt")).toBe("untracked\n");
  });
});

describe("replaceHead", () => {
  const replace = (from: string) => replaceHead({ ...commands, cwd: repository.primary, from, to: landing });

  test("replaces HEAD from the named commit, keeping uncommitted changes", async () => {
    repository.write(repository.primary, { "notes.txt": "uncommitted\n" });

    expect(await replace(before)).toEqual({ kind: "replaced" });

    expect(git(repository.primary, "rev-parse", "HEAD")).toBe(landing);
    expect(repository.read(repository.primary, "new.txt")).toBe("new\n");
    expect(git(repository.primary, "status", "--porcelain")).toBe("M notes.txt");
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
