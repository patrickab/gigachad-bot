/**
 * Landing a central branch of each kind (`land.ts`) in a real git repository: what the rules make of its commits, the
 * outcomes answered as values, and what follows a landing.
 */
import { describe, expect, test } from "bun:test";
import { readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadTaskFiles } from "../base/config.ts";
import { runCommand } from "../base/run.ts";
import { ifMissing } from "../base/util.ts";
import { caseDir, git, makeRepo, until, useCoreFixture } from "../task/core-test-kit.ts";
import { landHooksDir } from "../task/land-hook.ts";
import { commitOnCentral, KINDS, makeCentral } from "./central-test-kit.ts";
import type { CentralBranch, CentralKind } from "./central.ts";
import { followLanding, landCentral, type CentralLanding } from "./land.ts";

useCoreFixture();

const COMMITS_REF = "refs/factory/test-commits";

function commit(cwd: string, file: string, text: string): string {
  writeFileSync(join(cwd, file), text);
  git(cwd, "add", file);
  git(cwd, "commit", "-qm", `feat: ${file}`);
  return git(cwd, "rev-parse", "HEAD");
}

/** A central branch forked from `target` with two commits. */
async function centralBranch(kind: CentralKind, repo: string, target = "main"): Promise<CentralBranch> {
  const central = await makeCentral(kind, repo, target);
  commitOnCentral(central, "b.txt", "b\n");
  commitOnCentral(central, "c.txt", "c\n");
  return central;
}

/** The folder a landing runs in: a wave, which has no central worktree, is checked out for it. */
function landingFolder({ repo, branch, worktree }: CentralBranch): string {
  if (worktree !== null) return worktree;
  const folder = join(caseDir, "landing");
  git(repo, "worktree", "add", "-q", folder, branch);
  return folder;
}

async function landingOf(central: CentralBranch): Promise<CentralLanding> {
  const { repo, target } = central;
  const base = git(repo, "rev-parse", target);
  const { config } = await loadTaskFiles(runCommand, repo, base);
  return {
    root: landingFolder(central),
    base,
    config,
    recordAs: { kind: "landing", wave: null, plan: null, task: null },
    message: { title: "feat: landed", body: "" },
    squash: { ref: COMMITS_REF, message: () => "feat: landed", replaced: [] },
  };
}

const newCommits = (repo: string, since: string): string[] => git(repo, "log", "--format=%s", `${since}..main`).split("\n");

describe("landCentral", () => {
  test("a plan behind its target lands with every commit reachable from the target", async () => {
    const repo = makeRepo();
    const central = await centralBranch("plan", repo);
    const landing = await landingOf(central);
    const tip = git(repo, "rev-parse", central.branch);
    const targetTip = commit(repo, "main.txt", "main\n");

    const { result } = await landCentral(central, landing);

    expect(result).toMatchObject({ kind: "merged", merge: { commit: git(repo, "rev-parse", "main") } });
    for (const kept of [tip, targetTip]) expect(git(repo, "merge-base", kept, "main")).toBe(kept);
  });

  test("a wave lands as one commit on the target, its commits kept under the ref", async () => {
    const repo = makeRepo();
    const central = await centralBranch("wave", repo);
    const [before, tip] = [git(repo, "rev-parse", "main"), git(repo, "rev-parse", central.branch)];

    await landCentral(central, await landingOf(central));

    expect(newCommits(repo, before)).toEqual(["feat: landed"]);
    expect(git(repo, "rev-parse", COMMITS_REF)).toBe(tip);
  });

  test("a chat lands as one commit that holds its uncommitted changes", async () => {
    const repo = makeRepo();
    const central = await centralBranch("chat", repo);
    const before = git(repo, "rev-parse", "main");
    writeFileSync(join(central.worktree!, "open.txt"), "open\n");

    await landCentral(central, await landingOf(central));

    expect(newCommits(repo, before)).toEqual(["feat: landed"]);
    expect(git(repo, "show", "main:open.txt")).toBe("open");
  });

  test.each(KINDS)("a %s conflicting with its target answers the files, the target unmoved", async (kind) => {
    const repo = makeRepo();
    const central = await centralBranch(kind, repo);
    const landing = await landingOf(central);
    const targetTip = commit(repo, "b.txt", "main's b\n");

    const { result } = await landCentral(central, landing);

    expect(result).toMatchObject({ kind: "conflict", files: ["b.txt"] });
    expect(git(repo, "rev-parse", "main")).toBe(targetTip);
  });

  test.each(KINDS)("a %s whose gate fails answers the gate, the target unmoved", async (kind) => {
    const repo = makeRepo();
    const targetTip = commit(repo, "factory.yaml", 'gates: []\ntask_gates: [["false"]]\nmerge_gates: [["false"]]\n');
    const central = await centralBranch(kind, repo);

    const { result } = await landCentral(central, await landingOf(central));

    expect(result).toMatchObject({ kind: "gate_failed", run: { failing: { argv: ["false"] } } });
    expect(git(repo, "rev-parse", "main")).toBe(targetTip);
  });

  test("the merge gates do not run again on the proven commit", async () => {
    const repo = makeRepo();
    commit(repo, "factory.yaml", 'gates: []\nmerge_gates: [["false"]]\n');
    const central = await centralBranch("plan", repo);
    const provenCommit = git(repo, "rev-parse", central.branch);

    const { result } = await landCentral(central, { ...(await landingOf(central)), provenCommit });

    expect(result.kind).toBe("merged");
  });

  test("only a kind on blocking gates may skip them", async () => {
    const repo = makeRepo();
    const central = await centralBranch("plan", repo);
    const before = git(repo, "rev-parse", "main");

    await expect(landCentral(central, { ...(await landingOf(central)), skipsGates: true })).rejects.toThrow();

    expect(git(repo, "rev-parse", "main")).toBe(before);
  });
});

describe("followLanding", () => {
  const cases: [CentralKind, target: string, isHookRun: boolean][] = [
    ["plan", "main", true],
    ["plan", "side", true],
    ["wave", "main", false],
    ["chat", "main", true],
    ["chat", "side", false],
  ];
  test.each(cases)("a %s landed on %s runs hooks.after_land: %p", async (kind, target, isHookRun) => {
    const repo = makeRepo();
    const landed = commit(repo, "factory.yaml", 'gates: []\nhooks:\n  after_land: [["true"]]\n');
    git(repo, "branch", "side");
    const central = await centralBranch(kind, repo, target);
    const { config } = await landingOf(central);

    const push = await followLanding(central, landed, { config, env: process.env });

    const hookFiles = () => ifMissing(Promise.resolve().then(() => readdirSync(landHooksDir())), []);
    if (isHookRun) await until(async () => (await hookFiles()).some((name) => name.endsWith(".exit")));
    expect((await hookFiles()).some((name) => name.endsWith(".json"))).toBe(isHookRun);
    expect(push !== null).toBe(isHookRun);
  });
});
