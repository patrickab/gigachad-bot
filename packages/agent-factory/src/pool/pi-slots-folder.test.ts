/** Preparing and refreshing slot folders on real temp repositories: checkouts, cloned packages, installs and hooks. */
import { describe, expect, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { expectError, git, putCommandOnPath, until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, testPath, useCoreFixture } from "../task/core-test-kit.ts";
import { prepareSlotFolder, refreshSlotPackages, type SlotCheckout } from "./pi-slots-folder.ts";

useCoreFixture();

const HOOK_MARKER = "hook-ran";

function commitAll(repo: string, message: string): string {
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", message);
  return git(repo, "rev-parse", "HEAD");
}

/** A primary `.venv` and a stand-in `agent-venv` first on PATH that writes a fresh `.venv` in its cwd. */
function withFakeAgentVenv(repo: string): void {
  mkdirSync(join(repo, ".venv", "bin"), { recursive: true });
  writeFileSync(join(repo, ".venv", "bin", "python"), "");
  chmodSync(join(repo, ".venv", "bin", "python"), 0o755);
  putCommandOnPath("agent-venv", `#!/bin/sh\nmkdir -p .venv && touch .venv/pyvenv.cfg\n`);
}

const slotDir = (): string => join(caseDir, "slot-1");

test("a submodule's files come into a new folder and stay when it is reset for another checkout", async () => {
  const library = makeRepo(false, "library");
  const repo = makeRepo();
  // Git clones a submodule from a local path only when told so.
  git(repo, "-c", "protocol.file.allow=always", "submodule", "--quiet", "add", library, "vendor/library");
  const first = commitAll(repo, "add the library");
  writeFileSync(join(repo, "a.txt"), "later\n");
  const second = commitAll(repo, "later");
  const dir = slotDir();
  const submoduleFile = join(dir, "vendor", "library", "a.txt");

  await prepareSlotFolder(repo, dir, { commit: first });
  expect(existsSync(submoduleFile)).toBe(true);

  await prepareSlotFolder(repo, dir, { commit: second });
  expect(readFileSync(join(dir, "a.txt"), "utf8")).toBe("later\n");
  expect(existsSync(submoduleFile)).toBe(true);
});

describe("prepareSlotFolder on a temp git repository", () => {
  const cases: { name: string; checkout: (commit: string) => SlotCheckout; attachedTo: string | null }[] = [
    { name: "a commit", checkout: (commit) => ({ commit }), attachedTo: null },
    { name: "a branch", checkout: () => ({ branch: "b" }), attachedTo: "b" },
  ];
  for (const { name, checkout, attachedTo } of cases) {
    test(`a reused folder ends at exactly ${name}`, async () => {
      const repo = makeRepo();
      writeFileSync(join(repo, ".gitignore"), "*.log\n.venv\nnode_modules\n");
      const target = commitAll(repo, "ignore logs");
      git(repo, "branch", "b");
      writeFileSync(join(repo, "a.txt"), "later\n");
      const later = commitAll(repo, "later");
      const dir = slotDir();
      git(repo, "worktree", "add", "--quiet", "--detach", dir, later);
      writeFileSync(join(dir, "a.txt"), "modified\n");
      writeFileSync(join(dir, "untracked.txt"), "x\n");
      writeFileSync(join(dir, "ignored.log"), "x\n");
      mkdirSync(join(dir, ".venv"));
      writeFileSync(join(dir, ".venv", "stale"), "x\n");
      mkdirSync(join(dir, "node_modules"));
      writeFileSync(join(dir, "node_modules", "kept"), "x\n");
      withFakeAgentVenv(repo);

      await prepareSlotFolder(repo, dir, checkout(target));

      expect(git(dir, "rev-parse", "HEAD")).toBe(target);
      const branch = attachedTo === null ? "" : git(dir, "symbolic-ref", "--short", "HEAD");
      expect(branch).toBe(attachedTo ?? "");
      expect(git(dir, "status", "--porcelain", "--ignored")).toBe("!! .venv/\n!! node_modules/");
      expect(readdirSync(join(dir, ".venv"))).toEqual(["pyvenv.cfg"]);
      expect(readFileSync(join(dir, "a.txt"), "utf8")).toBe("a\n");
    });
  }
});

describe("prepareSlotFolder", () => {
  const cases: { name: string; checkout: SlotCheckout }[] = [
    { name: "branch", checkout: { branch: "missing" } },
    { name: "commit", checkout: { commit: "0123456789abcdef0123456789abcdef01234567" } },
  ];
  for (const { name, checkout } of cases) {
    test(`a missing ${name} is not_found and registers no worktree`, async () => {
      const repo = makeRepo();
      await expectError(prepareSlotFolder(repo, slotDir(), checkout), "not_found");
      expect(git(repo, "worktree", "list", "--porcelain")).not.toContain(slotDir());
      expect(existsSync(slotDir())).toBe(false);
    });
  }
});

/** A `git` first on PATH that runs `resetScript` for `git reset`, with the real git as `$REAL_GIT`, and the real git for the rest. */
function withFakeGitReset(resetScript: string): void {
  putCommandOnPath("git", `#!/bin/sh\nREAL_GIT='${Bun.which("git", { PATH: testPath })}'\nif [ "$1" = reset ]; then\n${resetScript}\nfi\nexec "$REAL_GIT" "$@"\n`);
}

describe("prepareSlotFolder on a reused folder whose git reset fails", () => {
  function reusedFolder(): { repo: string; dir: string; commit: string; indexLock: string } {
    const repo = makeRepo();
    const dir = slotDir();
    const commit = git(repo, "rev-parse", "HEAD");
    git(repo, "worktree", "add", "--quiet", "--detach", dir, commit);
    const indexLock = join(git(dir, "rev-parse", "--absolute-git-dir"), "index.lock");
    return { repo, dir, commit, indexLock };
  }

  test("an index.lock released after git's refusal does not fail the prepare", async () => {
    const { repo, dir, commit, indexLock } = reusedFolder();
    writeFileSync(join(dir, "a.txt"), "modified\n");
    writeFileSync(indexLock, "");
    withFakeGitReset(`"$REAL_GIT" "$@"; code=$?; rm -f '${indexLock}'; exit $code`);

    await prepareSlotFolder(repo, dir, { commit });

    expect(git(dir, "status", "--porcelain")).toBe("");
  });

  test("an index.lock that stays fails with git's message and is not deleted", async () => {
    const { repo, dir, commit, indexLock } = reusedFolder();
    writeFileSync(indexLock, "");

    await expect(prepareSlotFolder(repo, dir, { commit })).rejects.toThrow(`Unable to create '${indexLock}': File exists`);

    expect(existsSync(indexLock)).toBe(true);
  }, 20_000);

  test("another git error is not tried again", async () => {
    const { repo, dir, commit } = reusedFolder();
    const calls = join(caseDir, "reset-calls");
    withFakeGitReset(`echo reset >> '${calls}'; echo "fatal: Unable to create 'index.lock': Permission denied" >&2; exit 128`);

    await expect(prepareSlotFolder(repo, dir, { commit })).rejects.toThrow("Permission denied");

    expect(readFileSync(calls, "utf8")).toBe("reset\n");
  });
});

describe("prepareSlotFolder when one of the steps that run together fails", () => {
  /** A reused folder at another commit than `target`; its `git reset` and `agent-venv` are the given scripts. */
  function reusedFolder(resetScript: string, agentVenvScript: string): { repo: string; dir: string; target: string } {
    const repo = makeRepo();
    const dir = slotDir();
    git(repo, "worktree", "add", "--quiet", "--detach", dir, git(repo, "rev-parse", "HEAD"));
    writeFileSync(join(repo, "a.txt"), "later\n");
    const target = commitAll(repo, "later");
    withFakeAgentVenv(repo);
    putCommandOnPath("agent-venv", `#!/bin/sh\n${agentVenvScript}\n`);
    withFakeGitReset(resetScript);
    return { repo, dir, target };
  }
  const failed = (): string => join(caseDir, "step-failed");
  const failStep = (): string => `touch '${failed()}'; exit 1`;
  const awaitFailure = (): string => `while [ ! -e '${failed()}' ]; do sleep 0.01; done`;

  test("the files are at the checkout before a failed agent-venv is thrown", async () => {
    const { repo, dir, target } = reusedFolder(awaitFailure(), failStep());

    await expect(prepareSlotFolder(repo, dir, { commit: target })).rejects.toThrow("agent folder, agent-venv");

    expect(git(dir, "rev-parse", "HEAD")).toBe(target);
  });

  test("agent-venv has ended before a failed reset is thrown", async () => {
    const { repo, dir, target } = reusedFolder(failStep(), `${awaitFailure()}; mkdir .venv && touch .venv/pyvenv.cfg`);

    await expect(prepareSlotFolder(repo, dir, { commit: target })).rejects.toThrow("agent folder, reset to checkout");

    expect(existsSync(join(dir, ".venv", "pyvenv.cfg"))).toBe(true);
  });
});

/** Stand-in `agent-subvol` first on PATH: clone copies, ensure and drop do nothing (drop leaves a plain directory). */
function withFakeAgentSubvol(): void {
  putCommandOnPath("agent-subvol", `#!/bin/sh\n[ "$1" = clone ] && exec cp -a "$2" "$3"\nexit 0\n`);
}

/** A repository whose after_create hook touches `HOOK_MARKER` and whose root lockfile and primary node_modules are at v1. */
function packagesRepo(): { repo: string; commit: string } {
  const repo = makeRepo(false);
  writeFileSync(join(repo, "factory.yaml"), `gates: []\nhooks:\n  after_create:\n    - [sh, -c, "touch ${HOOK_MARKER}"]\n`);
  writeFileSync(join(repo, ".gitignore"), `node_modules\n${HOOK_MARKER}\n`);
  writeFileSync(join(repo, "bun.lock"), "v1\n");
  const commit = commitAll(repo, "lock v1");
  mkdirSync(join(repo, "node_modules"));
  writeFileSync(join(repo, "node_modules", "version"), "v1\n");
  return { repo, commit };
}

describe("refreshSlotPackages with stand-ins of the agent-subvol CLI", () => {
  test("a prepared folder whose lockfile changed gets that package directory reinstalled, an unchanged one nothing", async () => {
    withFakeAgentSubvol();
    const { repo, commit } = packagesRepo();
    const dir = slotDir();
    await prepareSlotFolder(repo, dir, { commit });
    rmSync(join(dir, HOOK_MARKER));
    const hookRan = (): boolean => existsSync(join(dir, HOOK_MARKER));

    expect(await refreshSlotPackages(dir)).toEqual([]);
    expect(hookRan()).toBe(false);

    writeFileSync(join(dir, "bun.lock"), "v2\n");
    writeFileSync(join(repo, "node_modules", "version"), "v2\n");
    expect(await refreshSlotPackages(dir)).toEqual(["."]);
    expect(readFileSync(join(dir, "node_modules", "version"), "utf8")).toBe("v2\n");
    expect(hookRan()).toBe(true);

    rmSync(join(dir, HOOK_MARKER));
    expect(await refreshSlotPackages(dir)).toEqual([]);
    expect(hookRan()).toBe(false);
  });

  test("a package directory whose node_modules the primary dropped loses the slot's too and runs the hook; a new one is cloned", async () => {
    withFakeAgentSubvol();
    const { repo } = packagesRepo();
    mkdirSync(join(repo, "member"));
    writeFileSync(join(repo, "member", "bun.lock"), "m1\n");
    const commit = commitAll(repo, "member");
    mkdirSync(join(repo, "member", "node_modules"));
    const dir = slotDir();
    await prepareSlotFolder(repo, dir, { commit });
    expect(existsSync(join(dir, "member", "node_modules"))).toBe(true);
    rmSync(join(dir, HOOK_MARKER));

    // The member moves into the root workspace: the primary has no member/node_modules any more
    rmSync(join(repo, "member", "node_modules"), { recursive: true });
    expect(await refreshSlotPackages(dir)).toEqual([]);
    expect(existsSync(join(dir, "member", "node_modules"))).toBe(false);
    expect(existsSync(join(dir, HOOK_MARKER))).toBe(true);

    // A package directory the primary gained since the slot was prepared is cloned at the next refresh
    mkdirSync(join(dir, "other"));
    mkdirSync(join(repo, "other", "node_modules"), { recursive: true });
    expect(await refreshSlotPackages(dir)).toEqual(["other"]);
  });

  test("a directory that is no slot folder answers [] and runs no hook", async () => {
    withFakeAgentSubvol();
    const { repo, commit } = packagesRepo();
    const slot = slotDir();
    await prepareSlotFolder(repo, slot, { commit });
    rmSync(join(slot, HOOK_MARKER));
    // A refresh that reached the enclosing slot folder would reinstall it
    writeFileSync(join(slot, "bun.lock"), "v2\n");
    const inside = join(slot, "sub");
    const plain = join(caseDir, "plain");
    mkdirSync(inside);
    mkdirSync(plain);
    for (const dir of [repo, inside, plain, join(caseDir, "missing")]) {
      expect(await refreshSlotPackages(dir)).toEqual([]);
      expect(existsSync(join(dir, HOOK_MARKER))).toBe(false);
    }
    expect(existsSync(join(slot, HOOK_MARKER))).toBe(false);
  });
});

/** Whether bun links the workspace package `name` in the node_modules of `dir`. */
const isLinked = (dir: string, name: string): boolean => existsSync(join(dir, "node_modules", name, "package.json"));

/** Adds the workspace package `name` to `repo` and its bun.lock, and commits both; its node_modules stay as they are. */
function addWorkspacePackage(repo: string, name: string): string {
  mkdirSync(join(repo, "packages", name), { recursive: true });
  writeFileSync(join(repo, "packages", name, "package.json"), JSON.stringify({ name, version: "1.0.0" }));
  bunInstall(repo, "--lockfile-only");
  return commitAll(repo, `add ${name}`);
}

function bunInstall(repo: string, ...args: string[]): void {
  const result = Bun.spawnSync(["bun", "install", ...args], { cwd: repo, env: process.env });
  if (result.exitCode !== 0) throw new Error(result.stderr.toString());
}

/** A bun workspace with the package `first` installed, whose installs hold `.git/packages.lock`. */
function lockedWorkspaceRepo(): { repo: string; commit: string; lock: string } {
  const repo = makeRepo(false);
  const lock = join(repo, ".git", "packages.lock");
  writeFileSync(lock, "");
  writeFileSync(join(repo, ".gitignore"), "node_modules\n");
  writeFileSync(join(repo, "package.json"), JSON.stringify({ name: "root", private: true, workspaces: ["packages/*"] }));
  writeFileSync(join(repo, "bunfig.toml"), '[install]\nlinker = "hoisted"\n');
  const commit = addWorkspacePackage(repo, "first");
  bunInstall(repo);
  return { repo, commit, lock };
}

/** A repository with the npm package `@scope/first` installed, whose installs hold `.git/packages.lock`. */
function lockedNpmRepo(): { repo: string; commit: string } {
  const repo = makeRepo(false);
  writeFileSync(join(repo, ".git", "packages.lock"), "");
  writeFileSync(join(repo, ".gitignore"), "node_modules\n");
  mkdirSync(join(repo, "local", "@scope", "first"), { recursive: true });
  writeFileSync(join(repo, "local", "@scope", "first", "package.json"), JSON.stringify({ name: "@scope/first", version: "1.0.0" }));
  writeFileSync(join(repo, "package.json"), JSON.stringify({ name: "root", private: true, dependencies: { "@scope/first": "file:local/@scope/first" } }));
  const installed = Bun.spawnSync(["npm", "install", "--offline", "--no-audit", "--no-fund"], { cwd: repo, env: process.env });
  expect(installed.exitCode).toBe(0);
  return { repo, commit: commitAll(repo, "npm package") };
}

/** A `flock` first on PATH that creates the answered file and then runs the real one. */
function withAnnouncedFlock(): string {
  const announced = join(caseDir, "flock-called");
  putCommandOnPath("flock", `#!/bin/sh\ntouch '${announced}'\nexec '${Bun.which("flock", { PATH: testPath })}' "$@"\n`);
  return announced;
}

/** An `npm` first on PATH that notes each run and then runs the real one: how many runs there were. */
function withCountedNpm(): () => number {
  const runs = join(caseDir, "npm-runs");
  writeFileSync(runs, "");
  putCommandOnPath("npm", `#!/bin/sh\necho run >> '${runs}'\nexec '${Bun.which("npm", { PATH: testPath })}' "$@"\n`);
  return () => readFileSync(runs, "utf8").split("\n").filter(Boolean).length;
}

describe("prepareSlotFolder on a primary whose installs hold packages.lock", () => {
  test("a clone waits for the install running in the primary", async () => {
    withFakeAgentSubvol();
    const { repo, commit, lock } = lockedWorkspaceRepo();
    const dir = slotDir();
    const lateFile = join("node_modules", "written-last");
    const install = Bun.spawn(["flock", lock, "sh", "-c", "echo held; cat"], { stdin: "pipe", stdout: "pipe" });
    try {
      await install.stdout.getReader().read();
      const flockCalled = withAnnouncedFlock();

      const prepared = prepareSlotFolder(repo, dir, { commit });
      await Promise.race([prepared, until(() => existsSync(flockCalled))]);
      writeFileSync(join(repo, lateFile), "");
      install.stdin.end();
      await prepared;

      expect(existsSync(join(dir, lateFile))).toBe(true);
    } finally {
      install.kill();
      await install.exited;
    }
  });

  test("a folder cloned from node_modules that lag behind the lockfile gets the missing package", async () => {
    withFakeAgentSubvol();
    const { repo } = lockedWorkspaceRepo();
    const commit = addWorkspacePackage(repo, "second");
    const dir = slotDir();

    await prepareSlotFolder(repo, dir, { commit });

    expect(isLinked(repo, "second")).toBe(false);
    expect(isLinked(dir, "second")).toBe(true);
  });

  test("a reused folder whose record matches but whose node_modules lack a package gets it back", async () => {
    withFakeAgentSubvol();
    const { repo, commit } = lockedWorkspaceRepo();
    const dir = slotDir();
    await prepareSlotFolder(repo, dir, { commit });
    rmSync(join(dir, "node_modules", "first"), { recursive: true });

    await prepareSlotFolder(repo, dir, { commit });

    expect(isLinked(dir, "first")).toBe(true);
  });

  test("a reused folder whose lockfile changed gets its packages reinstalled", async () => {
    withFakeAgentSubvol();
    const { repo, commit } = lockedWorkspaceRepo();
    const changed = addWorkspacePackage(repo, "second");
    const dir = slotDir();
    await prepareSlotFolder(repo, dir, { commit });
    expect(isLinked(dir, "second")).toBe(false);

    await prepareSlotFolder(repo, dir, { commit: changed });

    expect(isLinked(dir, "second")).toBe(true);
  });

  test("npm installs again only once something changed what it installed", async () => {
    withFakeAgentSubvol();
    const { repo, commit } = lockedNpmRepo();
    const npmRuns = withCountedNpm();
    const dir = slotDir();
    await prepareSlotFolder(repo, dir, { commit });
    expect(npmRuns()).toBe(1);

    await prepareSlotFolder(repo, dir, { commit });
    expect(npmRuns()).toBe(1);

    rmSync(join(dir, "node_modules", "@scope", "first"), { recursive: true });
    await prepareSlotFolder(repo, dir, { commit });
    expect(npmRuns()).toBe(2);
    expect(isLinked(dir, "@scope/first")).toBe(true);
  });

  test("npm runs in one clone of a complete primary, and in every clone of one that lacks a package", async () => {
    withFakeAgentSubvol();
    const { repo, commit } = lockedNpmRepo();
    const npmRuns = withCountedNpm();
    await prepareSlotFolder(repo, slotDir(), { commit });
    await prepareSlotFolder(repo, join(caseDir, "second-slot"), { commit });
    expect(npmRuns()).toBe(1);
    expect(isLinked(join(caseDir, "second-slot"), "@scope/first")).toBe(true);

    rmSync(join(repo, "node_modules", "@scope", "first"), { recursive: true });
    for (const [name, runs] of [["third-slot", 2], ["fourth-slot", 3]] as const) {
      await prepareSlotFolder(repo, join(caseDir, name), { commit });
      expect(npmRuns()).toBe(runs);
      expect(isLinked(join(caseDir, name), "@scope/first")).toBe(true);
    }
  });

  test("a failed install fails the prepare with its reason and is done anew", async () => {
    withFakeAgentSubvol();
    const { repo, commit } = lockedWorkspaceRepo();
    const dir = slotDir();
    const lockfile = readFileSync(join(repo, "bun.lock"), "utf8");
    writeFileSync(join(repo, "bun.lock"), "no lockfile\n");
    const broken = commitAll(repo, "break the lockfile");

    await expect(prepareSlotFolder(repo, dir, { commit: broken })).rejects.toThrow("bun install --frozen-lockfile");
    writeFileSync(join(dir, "bun.lock"), lockfile);
    expect(await refreshSlotPackages(dir)).toEqual(["."]);

    await prepareSlotFolder(repo, dir, { commit });
    expect(await refreshSlotPackages(dir)).toEqual([]);
    expect(isLinked(dir, "first")).toBe(true);
  });

  test("a branch whose manifest is ahead of its bun.lock fails the prepare naming the disagreement", async () => {
    withFakeAgentSubvol();
    const { repo } = lockedWorkspaceRepo();
    const lockfile = readFileSync(join(repo, "bun.lock"), "utf8");
    addWorkspacePackage(repo, "second");
    writeFileSync(join(repo, "bun.lock"), lockfile);
    const commit = commitAll(repo, "leave the lockfile behind");

    await expect(prepareSlotFolder(repo, slotDir(), { commit })).rejects.toThrow("bun.lock disagree");
  });
});

describe("prepareSlotFolder with stand-ins of the agent-subvol CLI", () => {
  test("a slot prepared again after the primary lost a package directory's node_modules no longer holds it", async () => {
    withFakeAgentSubvol();
    const { repo } = packagesRepo();
    mkdirSync(join(repo, "member"));
    writeFileSync(join(repo, "member", "bun.lock"), "m1\n");
    const commit = commitAll(repo, "member");
    mkdirSync(join(repo, "member", "node_modules"));
    const dir = slotDir();
    await prepareSlotFolder(repo, dir, { commit });
    expect(existsSync(join(dir, "member", "node_modules"))).toBe(true);

    rmSync(join(repo, "member", "node_modules"), { recursive: true });
    await prepareSlotFolder(repo, dir, { commit });

    expect(existsSync(join(dir, "member", "node_modules"))).toBe(false);
    expect(existsSync(join(dir, "node_modules"))).toBe(true);
  });

  test("node_modules follow the lockfile, after_create runs after each clone and not on a reused folder", async () => {
    withFakeAgentSubvol();
    const { repo, commit: first } = packagesRepo();
    const dir = slotDir();
    const hookRan = (): boolean => existsSync(join(dir, HOOK_MARKER));
    const folderVersion = (): string => readFileSync(join(dir, "node_modules", "version"), "utf8");

    await prepareSlotFolder(repo, dir, { commit: first });
    expect(folderVersion()).toBe("v1\n");
    expect(hookRan()).toBe(true);

    writeFileSync(join(repo, "bun.lock"), "v2\n");
    const second = commitAll(repo, "lock v2");
    writeFileSync(join(repo, "node_modules", "version"), "v2\n");
    await prepareSlotFolder(repo, dir, { commit: second });
    expect(folderVersion()).toBe("v2\n");
    expect(hookRan()).toBe(true);

    await prepareSlotFolder(repo, dir, { commit: second });
    expect(folderVersion()).toBe("v2\n");
    expect(hookRan()).toBe(false);

    git(repo, "checkout", "--quiet", "-b", "other");
    writeFileSync(join(repo, "bun.lock"), "v3\n");
    const third = commitAll(repo, "lock v3");
    git(repo, "checkout", "--quiet", "main");
    await prepareSlotFolder(repo, dir, { commit: third });
    expect(hookRan()).toBe(true);
  });
});
