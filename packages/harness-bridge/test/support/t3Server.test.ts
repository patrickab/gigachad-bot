// Tests the rig's fork checkout resolution: the pin file, the `T3_CHECKOUT` override and the pinned
// cache worktree, on a throwaway git repository (never the real fork).
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { ensurePinnedCheckout, readForkPin, type PinnedFork } from "./t3Server";

const PIN_PATH = join(import.meta.dir, "..", "..", "t3-fork.pin");
const MISSING_COMMIT = "0".repeat(40);

/** Prints the rig's `T3_CHECKOUT` as a fresh process sees it under `environment`. */
function checkoutSeenWith(environment: Record<string, string>): string {
  const script = `import { T3_CHECKOUT } from "./test/support/t3Server"; console.log(T3_CHECKOUT);`;
  const { T3_CHECKOUT: _ignored, ...inherited } = process.env;
  return execFileSync(process.execPath, ["-e", script], {
    cwd: join(import.meta.dir, "..", ".."),
    env: { ...inherited, ...environment },
    encoding: "utf8",
  }).trim();
}

function git(repository: string, ...args: string[]): string {
  return execFileSync("git", ["-C", repository, ...args], { encoding: "utf8" }).trim();
}

describe("pin resolution", () => {
  test("the rig runs the pinned commit's cache worktree by default", () => {
    const pinnedCommit = readFileSync(PIN_PATH, "utf8").trim();
    expect(checkoutSeenWith({})).toEndWith(join("t3-fork", pinnedCommit));
  });

  test("env T3_CHECKOUT overrides the pinned checkout", () => {
    expect(checkoutSeenWith({ T3_CHECKOUT: "/tmp/experiment" })).toBe("/tmp/experiment");
  });

  test.each(["", "178e739cdb", `${MISSING_COMMIT}0`, "z".repeat(40)])("a pin of %p is refused", async (content) => {
    const directory = await mkdtemp(join(tmpdir(), "harness-bridge-pin-"));
    try {
      await writeFile(join(directory, "t3-fork.pin"), `${content}\n`);
      expect(() => readForkPin(join(directory, "t3-fork.pin"))).toThrow();
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
});

describe("pinned checkout", () => {
  let root: string;
  let repository: string;
  let commit: string;

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "harness-bridge-fork-"));
    repository = join(root, "fork");
    execFileSync("git", ["init", "--quiet", repository]);
    await writeFile(join(repository, "README.md"), "fork\n");
    git(repository, "add", "README.md");
    git(repository, "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "--quiet", "-m", "init");
    commit = git(repository, "rev-parse", "HEAD");
  });

  afterEach(async () => {
    await rm(root, { recursive: true, force: true });
  });

  function forkAt(pinnedCommit: string): PinnedFork {
    return {
      repository,
      commit: pinnedCommit,
      checkoutPath: join(root, "cache", pinnedCommit),
      installArgv: ["mkdir", "node_modules"],
    };
  }

  test("concurrent starts create one detached, installed worktree at the pinned commit", async () => {
    const fork = forkAt(commit);
    await Promise.all([ensurePinnedCheckout(fork), ensurePinnedCheckout(fork)]);

    expect(git(fork.checkoutPath, "rev-parse", "HEAD")).toBe(commit);
    expect(git(fork.checkoutPath, "branch", "--show-current")).toBe("");
    expect(existsSync(join(fork.checkoutPath, "node_modules"))).toBe(true);
    expect(existsSync(`${fork.checkoutPath}.lock`)).toBe(false);
  });

  test("a commit the fork repository lacks fails naming the pin", async () => {
    const fork = forkAt(MISSING_COMMIT);
    await expect(ensurePinnedCheckout(fork)).rejects.toThrow(MISSING_COMMIT);
    expect(existsSync(fork.checkoutPath)).toBe(false);
  });
});
