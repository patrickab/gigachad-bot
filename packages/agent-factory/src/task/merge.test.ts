/**
 * Integration tests of the side-effect modules (`run.ts`, `git.ts`, `merge.ts`: what the factory decides of a merge; queue,
 * batch and move mechanics are proven in `packages/merge-queue`) against throwaway git repos in a temp
 * dir. Every git call names its repo with `-C`, the user's global git config is left out.
 */
import { afterAll, describe, expect } from "bun:test";
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { renderChangelog } from "memory-store/changelog";
import { readNote, repoStoreName, writeNote } from "memory-store/repo-map";
import { DEFAULT_PROTECTED, type FactoryConfig } from "../base/config.ts";
import { abortLeftoverRebase, mergeWithMarkers, snapshotTree, taskBase, taskGit, treeDiff } from "../base/git.ts";
import { STACK_SUBJECT } from "./launch.ts";
import { SCRATCH_FOLDER } from "../agents/prompts.ts";
import { mergeLandingCommit } from "./landing-commit.ts";
import { commitMessageFallback } from "./commitmsg.ts";
import { mergeTask, type MergeInput, type MergeOutcome } from "./merge.ts";
import { commitRestingWork, createScratchFolder, rebaseWorktree } from "./prepare-branch.ts";
import { pool, type Pool } from "memory-store/slot-pool";
import { MERGE_ATTEMPTS } from "merge-queue";
import { readRunFacts } from "../base/run-facts.ts";
import { caseSerial, caseTests, restoreEnv, until } from "../base/base-test-kit.ts";
import { setMachine, TASK_AGENTS } from "./core-test-kit.ts";
import { CommandRunner, type Exec } from "../base/run.ts";
import { runBooked } from "../pool/core-budget.ts";
import type { MergeData, Settings } from "../answers.ts";
import type { Task } from "./state.ts";

const savedEnv = { ...process.env };
process.env.GIT_CONFIG_GLOBAL = "/dev/null";
process.env.GIT_CONFIG_SYSTEM = "/dev/null";
afterAll(() => restoreEnv(savedEnv));

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-merge-test-")));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const runner = new CommandRunner();
const settings: Settings = { branch: "main", maxRounds: 3 };
const noGates: FactoryConfig = { worktree: true, hooks: { after_create: [], after_merge: [], after_land: [] }, gates: [], merge_gates: [], task_gates: [], protected: DEFAULT_PROTECTED, push: true, render_map: true, changelog: false, gates_at_task_merge: true, merge_batch: 1 };
/** `noGates` whose round and merge gates are both `gates`, as a `factory.yaml` without `merge_gates` reads. */
const gated = (gates: string[][], rest: Partial<FactoryConfig> = {}): FactoryConfig => ({ ...noGates, gates, merge_gates: gates, ...rest });

/** The `factory-merge` data of a merge that merged or failed; throws for a conflict or a failed gate. */
function mergeData(outcome: MergeOutcome): MergeData {
  if (outcome.result.kind !== "merged" && outcome.result.kind !== "failed") throw new Error(`the merge ended ${outcome.result.kind}, no merge data`);
  return outcome.result.merge;
}

function gitIn(root: string, ...args: string[]): string {
  return execFileSync("git", ["-C", root, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
}

/** Made once, copied for every test: a repo on `main` with one commit holding `README.md` and `factory.yaml`. */
const repoTemplate = join(scratch, "repo-template");
mkdirSync(repoTemplate);
gitIn(repoTemplate, "init", "--quiet", "--initial-branch", "main");
gitIn(repoTemplate, "config", "user.name", "Factory Test");
gitIn(repoTemplate, "config", "user.email", "factory@test.invalid");
// Else each commit, merge and rebase starts git's maintenance, which has nothing to do in these repos.
gitIn(repoTemplate, "config", "maintenance.auto", "false");
writeFileSync(join(repoTemplate, "README.md"), "readme\n");
writeFileSync(join(repoTemplate, "factory.yaml"), "gates: []\n");
gitIn(repoTemplate, "add", "-A");
gitIn(repoTemplate, "commit", "--quiet", "-m", "base");

/** The running test's repo: its own copy of `repoTemplate`. */
const repo = (): string => join(scratch, `repo-${caseSerial()}`);
const test = caseTests(() => cpSync(repoTemplate, repo(), { recursive: true }));

/** A linked worktree of `repo` on a new branch, as a task gets one. */
function addWorktree(branch: string): string {
  const path = join(scratch, `wt-${caseSerial()}-${branch}`);
  gitIn(repo(), "worktree", "add", "--quiet", "-b", branch, path);
  return path;
}

async function taskIn(root: string, title = "Task title"): Promise<Task> {
  return { title, request: "do it", settings, agents: TASK_AGENTS, ...(await taskGit(runner.run, root, "main")) };
}

/** The running test's queue of merges into `main`, read through the pool's surface. */
const mergeQueue = (): Pool<string> => pool<string>({ dir: join(repo(), ".git", "factory-merge-pool", "targets", "main"), size: 1, pollMs: 10 });

/** A task's merge, its merge gates the change's gates and its round gates `config.gates`. */
function input(root: string, task: Task, config: FactoryConfig, round = 1): MergeInput {
  const lands = { kind: "committed-worktree" as const, message: commitMessageFallback(task.title) };
  const gates = { kind: "change" as const, list: config.merge_gates, ownTests: false, roundGates: config.gates };
  return { recordAs: { kind: "merge", wave: null, plan: null, task: null, taskId: null }, exec: runner.run, cleanup: runner.cleanup, root, round, task, config, lands, gates, intent: () => undefined };
}

type CentralLandingKind = Pick<MergeInput, "lands" | "gates">;
/** A wave's landing: a merge commit after the full suite, its branch's commits kept under a ref. */
const waveLanding = (name: string): CentralLandingKind => ({
  lands: { kind: "merge-commit", merge: { ref: `refs/factory/waves/${name}`, message: () => "landed", replaced: [] } },
  gates: { kind: "full-suite" },
});
/** A plan's landing: a merge commit after the full suite, without a ref since its branch stays. */
const planLanding: CentralLandingKind = { lands: { kind: "merge-commit", merge: { ref: null, message: () => "landed", replaced: [] } }, gates: { kind: "full-suite" } };
const parentsOf = (revision: string): string[] => gitIn(repo(), "show", "-s", "--format=%P", revision).split(" ");

describe("taskGit and the task's diff", () => {
  test("refuses the main checkout and a directory that is not the root of a checkout", async () => {
    await expect(taskGit(runner.run, repo(), "main")).rejects.toThrow();
    mkdirSync(join(repo(), "sub"));
    await expect(taskGit(runner.run, join(repo(), "sub"), "main")).rejects.toThrow();
    await expect(taskGit(runner.run, scratch, "main")).rejects.toThrow();
  });

  test("the diff holds tracked changes and untracked files, and leaves the index alone", async () => {
    const worktree = addWorktree("task-d");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "README.md"), "readme changed\n");
    writeFileSync(join(worktree, "new.txt"), "brand new\n");
    const diff = await treeDiff(runner.run, worktree, await taskBase(runner.run, worktree, task), await snapshotTree(runner.run, worktree));
    expect(diff.base).toBe(task.baseSha);
    expect(diff.paths.sort()).toEqual(["README.md", "new.txt"]);
    expect(diff.patch).toContain("+readme changed");
    expect(diff.patch).toContain("+brand new");
    expect(gitIn(worktree, "status", "--porcelain")).toBe("M README.md\n?? new.txt");
  });

  test("the snapshot holds a same-size edit made within the index's timestamp (racily clean)", async () => {
    const worktree = addWorktree("task-r");
    gitIn(worktree, "config", "core.trustctime", "false");
    const file = join(worktree, "README.md");
    const index = gitIn(worktree, "rev-parse", "--path-format=absolute", "--git-path", "index");
    // The index and its entry stamped the same past second, as when an edit follows the checkout within that second.
    const past = new Date("2020-01-01T00:00:00Z");
    utimesSync(file, past, past);
    gitIn(worktree, "update-index", "--refresh");
    writeFileSync(file, "README\n");
    utimesSync(file, past, past);
    utimesSync(index, past, past);
    const tree = await snapshotTree(runner.run, worktree);
    expect(gitIn(worktree, "show", `${tree}:README.md`)).toBe("README");
  });

  test("a tracked-only snapshot takes a checkout mid merge whose unmerged paths are gone from disk", async () => {
    const worktree = addWorktree("task-u");
    writeFileSync(join(worktree, "modified.txt"), "base\n");
    gitIn(worktree, "add", "modified.txt");
    gitIn(worktree, "commit", "--quiet", "-m", "base");
    gitIn(worktree, "branch", "theirs");
    gitIn(worktree, "mv", "README.md", "ours.md");
    writeFileSync(join(worktree, "modified.txt"), "ours\n");
    gitIn(worktree, "commit", "--quiet", "-am", "ours");
    gitIn(worktree, "checkout", "--quiet", "theirs");
    gitIn(worktree, "mv", "README.md", "theirs.md");
    gitIn(worktree, "rm", "--quiet", "modified.txt");
    gitIn(worktree, "commit", "--quiet", "-m", "theirs");
    gitIn(worktree, "checkout", "--quiet", "task-u");
    expect(() => gitIn(worktree, "merge", "--quiet", "theirs")).toThrow();
    rmSync(join(worktree, "modified.txt"));

    const tree = await snapshotTree(runner.run, worktree, { trackedOnly: true });

    expect(gitIn(worktree, "ls-tree", "--name-only", tree).split("\n")).toEqual(["factory.yaml", "ours.md", "theirs.md"]);
  });

  test("abortLeftoverRebase puts a worktree a killed process left mid-rebase back on its branch", async () => {
    const worktree = addWorktree("task-m");
    writeFileSync(join(repo(), "README.md"), "main version\n");
    gitIn(repo(), "commit", "--quiet", "-am", "main edit");
    writeFileSync(join(worktree, "README.md"), "task version\n");
    gitIn(worktree, "commit", "--quiet", "-am", "task edit");
    const tip = gitIn(worktree, "rev-parse", "HEAD");
    expect(() => gitIn(worktree, "rebase", "--quiet", "main")).toThrow();
    await abortLeftoverRebase(runner.cleanup, worktree);
    expect(gitIn(worktree, "symbolic-ref", "--short", "HEAD")).toBe("task-m");
    expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(tip);
    expect(existsSync(join(gitIn(worktree, "rev-parse", "--absolute-git-dir"), "rebase-merge"))).toBe(false);
  });
});

describe("commitRestingWork", () => {
  test("the commit at rest holds the coder's work but nothing of .factory-scratch/", async () => {
    const worktree = addWorktree("task-scratch");
    const task = await taskIn(worktree);
    await createScratchFolder(worktree);
    writeFileSync(join(worktree, SCRATCH_FOLDER, "probe.ts"), "probe\n");
    writeFileSync(join(worktree, "new.txt"), "brand new\n");
    expect(await commitRestingWork(runner.run, worktree, task)).toBeNull();
    expect(gitIn(worktree, "show", "--name-only", "--format=", "HEAD")).toBe("new.txt");
    expect(gitIn(worktree, "status", "--porcelain")).toBe("");
  });

  test("commits a stopped task's work but its protected paths; leaves a checkout that is not ready alone", async () => {
    writeFileSync(join(repo(), "factory.yaml"), "gates: []\nprotected: [secret.txt]\n");
    writeFileSync(join(repo(), "secret.txt"), "secret\n");
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "protect secret.txt");
    const cases = {
      changed: (worktree: string) => {
        writeFileSync(join(worktree, "README.md"), "readme changed\n");
        writeFileSync(join(worktree, "new.txt"), "brand new\n");
        writeFileSync(join(worktree, "secret.txt"), "changed secret\n");
      },
      unchanged: () => undefined,
      rebasing: (worktree: string) => {
        writeFileSync(join(repo(), "README.md"), "main version\n");
        gitIn(repo(), "commit", "--quiet", "-am", "main edit");
        writeFileSync(join(worktree, "README.md"), "task version\n");
        gitIn(worktree, "commit", "--quiet", "-am", "task edit");
        expect(() => gitIn(worktree, "rebase", "--quiet", "main")).toThrow();
      },
      detached: (worktree: string) => {
        writeFileSync(join(worktree, "README.md"), "readme changed\n");
        gitIn(worktree, "checkout", "--quiet", "--detach");
      },
    };
    for (const [branch, prepare] of Object.entries(cases)) {
      const worktree = addWorktree(branch);
      const task = await taskIn(worktree);
      prepare(worktree);
      const before = gitIn(repo(), "rev-parse", `refs/heads/${branch}`);
      const reason = await commitRestingWork(runner.run, worktree, task);
      const after = gitIn(repo(), "rev-parse", `refs/heads/${branch}`);
      if (branch === "changed") {
        expect([reason, gitIn(repo(), "rev-list", "--count", `${before}..${after}`)]).toEqual([null, "1"]);
        expect(gitIn(repo(), "show", `${after}:new.txt`)).toBe("brand new");
        expect(gitIn(repo(), "show", `${after}:README.md`)).toBe("readme changed");
        expect(gitIn(worktree, "status", "--porcelain")).toBe("M secret.txt");
      } else if (branch === "unchanged") {
        expect([reason, after]).toEqual([null, before]);
      } else {
        expect(reason, branch).not.toBeNull();
        expect(after, branch).toBe(before);
      }
    }
  });
});

describe("mergeTask", () => {
  test("commits with the title, rebases onto main, runs the gates again and fast-forwards the primary", async () => {
    const worktree = addWorktree("task-c");
    const task = await taskIn(worktree, "Add feature");
    writeFileSync(join(repo(), "other.txt"), "someone else\n");
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "other task");
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    const config = gated([["test", "-f", "other.txt"], ["test", "-f", "feature.txt"]], { worktree: true, hooks: { after_create: [], after_merge: [["touch", "synced"]], after_land: [] } });

    const outcome = await mergeTask(input(worktree, task, config, 2));

    expect(mergeData(outcome)).toEqual({ ok: true, commit: gitIn(repo(), "rev-parse", "HEAD"), error: null, depsSynced: false, files: 1, config: false });
    expect(outcome.gates.map((gate) => [gate.round, gate.phase, gate.argv.join(" "), gate.exitCode])).toEqual([
      [2, "merge_gates", "test -f other.txt", 0],
      [2, "merge_gates", "test -f feature.txt", 0],
    ]);
    expect(gitIn(repo(), "log", "--format=%s")).toBe("Add feature\nother task\nbase");
    expect(readFileSync(join(repo(), "feature.txt"), "utf8")).toBe("feature\n");
    expect(existsSync(join(repo(), ".git", "factory-merge.lock"))).toBe(true);
    expect(existsSync(join(repo(), "synced"))).toBe(false);
  });

  test("a change holding a merge's conflict markers never lands; a lone setext underline is no conflict", async () => {
    const worktree = addWorktree("task-markers");
    const task = await taskIn(worktree);
    const before = gitIn(repo(), "rev-parse", "main");
    writeFileSync(join(worktree, "README.md"), ["<<<<<<< ours", "task", "=======", "main", ">>>>>>> theirs", ""].join("\n"));
    writeFileSync(join(worktree, "title.md"), "Title\n=======\n");

    const { result } = await mergeTask(input(worktree, task, noGates));

    expect(result).toEqual({ kind: "conflict_markers", files: ["README.md"] });
    expect(gitIn(repo(), "rev-parse", "main")).toBe(before);
  });

  test("a merged task leaves one merge fact: the landed commit and the lines added and removed per file, null for a binary file", async () => {
    const worktree = addWorktree("task-facts");
    const task = await taskIn(worktree, "Change files");
    writeFileSync(join(worktree, "README.md"), "new readme\nsecond line\n");
    writeFileSync(join(worktree, "blob.bin"), Buffer.from([0, 1, 2, 0, 255]));
    const wave = crypto.randomUUID();
    const recordAs = { kind: "merge" as const, wave, plan: "plan-a", task: "key-a", taskId: "task-id-a" };

    mergeData(await mergeTask({ ...input(worktree, task, noGates), recordAs }));

    const { merges } = await readRunFacts({ wave });
    expect(merges).toHaveLength(1);
    const [fact] = merges;
    expect(fact).toMatchObject({ wave, plan: "plan-a", task: "key-a", taskId: "task-id-a", commit: gitIn(repo(), "rev-parse", "HEAD") });
    expect(fact.files).toHaveLength(2);
    expect(fact.files).toEqual(
      expect.arrayContaining([
        { path: "README.md", added: 2, removed: 1 },
        { path: "blob.bin", added: null, removed: null },
      ]),
    );
  });

  // The user's uncommitted change to `lines.txt` in the primary checkout, the task's change to it (or none).
  const lines = "1\n2\n3\n4\n5\n";
  for (const [name, task, user, after] of [
    ["does not overlap", null, "1\n2\n3\n4\nuser\n", "1\n2\n3\n4\nuser\n"],
    ["overlaps and applies after the merge", "task\n2\n3\n4\n5\n", "1\n2\n3\n4\nuser\n", "task\n2\n3\n4\nuser\n"],
  ] as const) {
    test(`an uncommitted change in the target's checkout that ${name}: merged, the change kept`, async () => {
      writeFileSync(join(repo(), "lines.txt"), lines);
      gitIn(repo(), "add", "-A");
      gitIn(repo(), "commit", "--quiet", "-m", "lines");
      const worktree = addWorktree("task-u");
      writeFileSync(join(worktree, "feature.txt"), "feature\n");
      if (task !== null) writeFileSync(join(worktree, "lines.txt"), task);
      writeFileSync(join(repo(), "lines.txt"), user);

      const outcome = await mergeTask(input(worktree, await taskIn(worktree), noGates));

      expect(mergeData(outcome)).toMatchObject({ ok: true, commit: gitIn(repo(), "rev-parse", "HEAD") });
      expect(readFileSync(join(repo(), "feature.txt"), "utf8")).toBe("feature\n");
      expect(readFileSync(join(repo(), "lines.txt"), "utf8")).toBe(after);
      expect(gitIn(repo(), "stash", "list")).toBe("");
    });
  }

  test("a move refused by the target checkout's colliding uncommitted changes fails naming them, the checkout as it was", async () => {
    writeFileSync(join(repo(), "lines.txt"), lines);
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "lines");
    const before = gitIn(repo(), "rev-parse", "HEAD");
    const worktree = addWorktree("task-x");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "lines.txt"), "task\n2\n3\n4\n5\n");
    gitIn(worktree, "commit", "--quiet", "-am", "task");
    writeFileSync(join(repo(), "lines.txt"), "user\n2\n3\n4\n5\n");
    gitIn(repo(), "add", "lines.txt");
    writeFileSync(join(repo(), "README.md"), "unstaged\n");

    const outcome = await mergeTask(input(worktree, task, noGates));

    expect(outcome.result).toMatchObject({ kind: "failed", checkoutCollides: ["lines.txt"] });
    expect(mergeData(outcome)).toMatchObject({ ok: false, commit: null });
    for (const named of [before, repo(), "lines.txt"]) expect(mergeData(outcome).error).toContain(named);
    expect(mergeData(outcome).error).not.toContain("\0");
    expect(gitIn(repo(), "rev-parse", "main")).toBe(before);
    expect(gitIn(repo(), "status", "--porcelain")).toBe("M README.md\nM  lines.txt");
    expect(gitIn(repo(), "stash", "list")).toBe("");
  });

  test("a wave of one commit lands as a merge commit too, its ref on that commit", async () => {
    const worktree = addWorktree("wave-s");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    gitIn(worktree, "add", "-A");
    gitIn(worktree, "commit", "--quiet", "-m", "feat: add feature");
    const [before, tip] = [gitIn(repo(), "rev-parse", "main"), gitIn(worktree, "rev-parse", "HEAD")];
    const outcome = await mergeTask({ ...input(worktree, task, noGates), ...waveLanding("one") });
    expect(mergeData(outcome).ok).toBe(true);
    expect(parentsOf("main")).toEqual([before, tip]);
    expect(gitIn(repo(), "rev-parse", "refs/factory/waves/one")).toBe(tip);
  });

  /** A central branch whose merge of the moved `main` resolved a conflict on README.md, and its task. */
  async function centralWithResolvedMerge(): Promise<{ worktree: string; task: Task; tip: string }> {
    const worktree = addWorktree("central");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "README.md"), "central version\n");
    gitIn(worktree, "commit", "--quiet", "-am", "feat: central edit");
    writeFileSync(join(repo(), "README.md"), "main version\n");
    gitIn(repo(), "commit", "--quiet", "-am", "main edit");
    expect(() => gitIn(worktree, "merge", "--quiet", "main")).toThrow();
    writeFileSync(join(worktree, "README.md"), "resolved\n");
    gitIn(worktree, "commit", "--quiet", "-am", "Merge main into central");
    return { worktree, task, tip: gitIn(worktree, "rev-parse", "HEAD") };
  }

  test("a branch holding a merge of its target lands as it is, the merge kept", async () => {
    const { worktree, task, tip } = await centralWithResolvedMerge();
    const before = gitIn(repo(), "rev-parse", "main");
    const outcome = await mergeTask({ ...input(worktree, task, noGates), ...planLanding });
    expect(mergeData(outcome).ok).toBe(true);
    expect(parentsOf("main")).toEqual([before, tip]);
  });

  test("a branch with merges behind its target gets the target merged in, its resolution kept", async () => {
    const { worktree, task, tip } = await centralWithResolvedMerge();
    writeFileSync(join(repo(), "other.txt"), "other\n");
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "main moves on");
    const moved = gitIn(repo(), "rev-parse", "main");
    const outcome = await mergeTask({ ...input(worktree, task, noGates), ...waveLanding("merged") });
    expect(mergeData(outcome).ok).toBe(true);
    // The ref keeps the branch's last commit, the merge of `main` into it.
    expect(gitIn(repo(), "rev-list", "--parents", "-n", "1", "refs/factory/waves/merged").split(" ").slice(1)).toEqual([tip, moved]);
    expect(gitIn(repo(), "show", "main:README.md")).toBe("resolved");
  });

  test("a plan landing behind its target keeps every commit of its branch reachable from the target", async () => {
    const worktree = addWorktree("central-k");
    const task = await taskIn(worktree);
    for (const file of ["a.txt", "b.txt"]) {
      writeFileSync(join(worktree, file), `${file}\n`);
      gitIn(worktree, "add", "-A");
      gitIn(worktree, "commit", "--quiet", "-m", `feat: ${file}`);
    }
    const branchCommits = gitIn(worktree, "rev-list", "main..HEAD").split("\n");
    writeFileSync(join(repo(), "other.txt"), "other\n");
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "main moves on");

    const outcome = await mergeTask({ ...input(worktree, task, noGates), ...planLanding, renderFailed: () => undefined });

    expect(mergeData(outcome).ok).toBe(true);
    const reachable = gitIn(repo(), "rev-list", "main").split("\n");
    expect(branchCommits.filter((commit) => !reachable.includes(commit))).toEqual([]);
  });

  test("mergeLandingCommit takes the commits of a replaced tip into the landing's history and lists them, never its stack commit", async () => {
    const onto = gitIn(repo(), "rev-parse", "main");
    const commit = (file: string, subject: string) => {
      writeFileSync(join(repo(), file), `${file}\n`);
      gitIn(repo(), "add", "-A");
      gitIn(repo(), "commit", "--quiet", "-m", subject);
    };
    gitIn(repo(), "checkout", "--quiet", "--detach", "main");
    commit("stack.txt", `${STACK_SUBJECT} of 1 reviewed changes`);
    commit("a.txt", "feat: a");
    commit("b.txt", "feat: b");
    const replaced = gitIn(repo(), "rev-parse", "HEAD");
    gitIn(repo(), "reset", "--quiet", "--hard", onto);
    commit("c.txt", "fix: resolve the conflict");
    const head = gitIn(repo(), "rev-parse", "HEAD");
    gitIn(repo(), "checkout", "--quiet", "main");

    let subjects: string[] = [];
    const message = (listed: string[]) => ((subjects = listed), "landed");
    const tree = gitIn(repo(), "rev-parse", `${head}^{tree}`);
    const landed = await mergeLandingCommit(runner.run, repo(), { head, onto, tree }, { ref: "refs/factory/waves/stack", message, replaced: [replaced] });
    expect([...subjects].sort()).toEqual(["feat: a", "feat: b", "fix: resolve the conflict"]);
    expect(gitIn(repo(), "rev-parse", `${landed}^{tree}`)).toBe(tree);
    const lastCommit = gitIn(repo(), "rev-parse", "refs/factory/waves/stack");
    expect(parentsOf(landed)).toEqual([onto, lastCommit]);
    expect(parentsOf(lastCommit)).toEqual([head, replaced]);
  });

  test("a wave whose target moves during its merge gates gets it merged in, and they run again on the tree that lands", async () => {
    const worktree = addWorktree("wave-moved");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    gitIn(worktree, "add", "-A");
    gitIn(worktree, "commit", "--quiet", "-m", "feat: add feature");
    const tip = gitIn(worktree, "rev-parse", "HEAD");
    const gatedTrees = join(worktree, "..", "moved-gated-trees");
    // Another merge lands while the first run of the gate goes on.
    const race = `git rev-parse 'HEAD^{tree}' >> ${gatedTrees}; test $(wc -l < ${gatedTrees}) -gt 1 || { echo other > ${repo()}/other.txt; git -C ${repo()} add other.txt; git -C ${repo()} commit --quiet -m other; }`;

    const outcome = await mergeTask({ ...input(worktree, task, { ...noGates, merge_gates: [["sh", "-c", race]] }), ...waveLanding("moved") });

    expect(mergeData(outcome).ok).toBe(true);
    const [formerTarget, lastCommit] = parentsOf("main");
    expect(gitIn(repo(), "log", "-1", "--format=%s", formerTarget)).toBe("other");
    expect(parentsOf(lastCommit)).toEqual([tip, formerTarget]);
    const trees = readFileSync(gatedTrees, "utf8").trim().split("\n");
    expect(trees).toHaveLength(2);
    expect(trees[1]).toBe(gitIn(repo(), "rev-parse", "main^{tree}"));
  });

  test("a branch merges its target without a conflict once its upstream's commits came both ways", async () => {
    const commitIn = (root: string, file: string, text: string): void => {
      writeFileSync(join(root, file), text);
      gitIn(root, "add", "-A");
      gitIn(root, "commit", "--quiet", "-m", `edit ${file}`);
    };
    const upstream = addWorktree("upstream");
    const downstream = addWorktree("downstream");
    const task = await taskIn(downstream);
    commitIn(upstream, "up.txt", "upstream\n");
    commitIn(repo(), "README.md", "main\n");
    gitIn(downstream, "merge", "--quiet", "--no-edit", "upstream");
    gitIn(downstream, "merge", "--quiet", "--no-edit", "main");
    // Changed on top of what each of the two brought: against either merge base alone one of them conflicts.
    commitIn(downstream, "up.txt", "downstream\n");
    commitIn(downstream, "README.md", "downstream\n");
    gitIn(repo(), "merge", "--quiet", "--no-ff", "--no-edit", "upstream");

    const outcome = await mergeTask({ ...input(downstream, task, noGates), ...waveLanding("downstream") });

    expect(mergeData(outcome).ok).toBe(true);
    expect([gitIn(repo(), "show", "main:up.txt"), gitIn(repo(), "show", "main:README.md")]).toEqual(["downstream", "downstream"]);
  });

  test("a merge removes the named acceptance tests the branch added, nothing else, and its gates run on the tree that lands", async () => {
    writeFileSync(join(repo(), "kept.txt"), "before\n");
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "chore: add kept");
    const worktree = addWorktree("wave-a");
    const task = await taskIn(worktree);
    mkdirSync(join(worktree, "checks"));
    writeFileSync(join(worktree, "checks/proof.ts"), "proof\n");
    writeFileSync(join(worktree, "test_acceptance_other.py"), "stays\n");
    writeFileSync(join(worktree, "kept.txt"), "after\n");
    gitIn(worktree, "add", "-A");
    gitIn(worktree, "commit", "--quiet", "-m", "feat: add feature");

    const gateTree = join(worktree, "..", "gate-tree");
    const config = { ...noGates, merge_gates: [["sh", "-c", `test ! -e checks/proof.ts && git rev-parse 'HEAD^{tree}' > ${gateTree}`]] };
    const acceptanceTests = ["checks/proof.ts", "kept.txt", "never/written.ts"];
    const outcome = await mergeTask({ ...input(worktree, task, config), ...waveLanding("accepted"), acceptanceTests });

    expect(mergeData(outcome).ok).toBe(true);
    const tree = gitIn(repo(), "ls-tree", "-r", "--name-only", "main").split("\n");
    expect([tree.includes("kept.txt"), tree.includes("test_acceptance_other.py"), tree.includes("checks/proof.ts")]).toEqual([true, true, false]);
    expect(readFileSync(gateTree, "utf8").trim()).toBe(gitIn(repo(), "rev-parse", "main^{tree}"));
  });

  test("a merge that changes a lockfile runs after_merge in the primary checkout", async () => {
    const worktree = addWorktree("task-d");
    const task = await taskIn(worktree);
    mkdirSync(join(worktree, "genai-host"));
    writeFileSync(join(worktree, "genai-host", "bun.lock"), "lock\n");
    const config: FactoryConfig = { ...noGates, hooks: { after_create: [], after_merge: [["touch", "synced"]], after_land: [] } };

    const outcome = await mergeTask(input(worktree, task, config, 1));

    expect(mergeData(outcome)).toMatchObject({ ok: true, depsSynced: true, error: null });
    expect(outcome.gates).toMatchObject([{ round: 1, phase: "after_merge", argv: ["touch", "synced"], exitCode: 0 }]);
    expect(existsSync(join(repo(), "synced"))).toBe(true);
    expect(existsSync(join(worktree, "synced"))).toBe(false);
  });

  test("rebases again and merges when the main branch moved during the merge gates", async () => {
    const worktree = addWorktree("task-f2");
    const task = await taskIn(worktree);
    gitIn(repo(), "commit", "--quiet", "--allow-empty", "-m", "earlier");
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    // The merge gate plays a second task that merges while this one's first gates run, once.
    const marker = join(worktree, "..", "raced-once");
    const race = `test -e ${marker} || { touch ${marker}; git -C ${repo()} commit --quiet --allow-empty -m raced; }`;
    const config = gated([["sh", "-c", race]]);

    const outcome = await mergeTask(input(worktree, task, config, 1));

    expect(mergeData(outcome)).toMatchObject({ ok: true, commit: gitIn(repo(), "rev-parse", "main") });
    expect(outcome.gates.map((gate) => gate.phase)).toEqual(["merge_gates", "merge_gates"]);
    expect(gitIn(repo(), "log", "--format=%s")).toBe(`${task.title}\nraced\nearlier\nbase`);
  });

  test("refuses when the main branch keeps moving through every merge attempt: no fast-forward, main untouched", async () => {
    const worktree = addWorktree("task-f");
    const task = await taskIn(worktree);
    gitIn(repo(), "commit", "--quiet", "--allow-empty", "-m", "earlier");
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    // The merge gate plays a second task that merges while this one's gates run, every time.
    const config = gated([["git", "-C", repo(), "commit", "--quiet", "--allow-empty", "-m", "raced"]]);

    const outcome = await mergeTask(input(worktree, task, config, 1));

    expect(outcome.result).toMatchObject({ kind: "failed", movedEveryAttempt: true });
    expect(mergeData(outcome)).toMatchObject({ ok: false, commit: null, depsSynced: false });
    expect(outcome.gates).toHaveLength(MERGE_ATTEMPTS);
    expect(gitIn(repo(), "log", "--format=%s")).toBe(`${"raced\n".repeat(MERGE_ATTEMPTS)}earlier\nbase`);
    expect(existsSync(join(repo(), "feature.txt"))).toBe(false);
  });

  test("a rebased change holding a file with a stale note lands", async () => {
    writeFileSync(join(repo(), "noted.ts"), "/** Noted. */\nexport const n = 1;\n");
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "noted");
    const store = { store: await repoStoreName(repo()) };
    const { contentHash } = await readNote(repo(), "noted.ts", store);
    await writeNote({ ...store, repositoryDir: repo(), path: "noted.ts", contentHash: contentHash!, author: { role: "coder", id: "t" }, summary: "Noted.", description: "", consumes: [], provides: [] });
    const worktree = addWorktree("task-n");
    const task = await taskIn(worktree);
    gitIn(repo(), "commit", "--quiet", "--allow-empty", "-m", "moved");
    writeFileSync(join(worktree, "noted.ts"), "/** Noted. */\nexport const n = 2;\n");

    const outcome = await mergeTask(input(worktree, task, noGates));

    expect(mergeData(outcome)).toMatchObject({ ok: true, commit: gitIn(repo(), "rev-parse", "main") });
    expect(readFileSync(join(repo(), "noted.ts"), "utf8")).toContain("n = 2");
  });

  test("a rebase conflict is aborted and reported with its files, a failing merge gate stops before the merge", async () => {
    const worktree = addWorktree("task-g");
    const task = await taskIn(worktree);
    writeFileSync(join(repo(), "README.md"), "main version\n");
    gitIn(repo(), "commit", "--quiet", "-am", "main edit");
    writeFileSync(join(worktree, "README.md"), "task version\n");

    const conflict = await mergeTask(input(worktree, task, noGates));
    expect(conflict.result).toEqual({ kind: "conflict", files: ["README.md"], stack: null });
    expect(gitIn(worktree, "status", "--porcelain")).toBe("");
    expect(gitIn(worktree, "symbolic-ref", "--short", "HEAD")).toBe("task-g");
    expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task version\n");

    const other = addWorktree("task-h");
    gitIn(repo(), "commit", "--quiet", "--allow-empty", "-m", "moved");
    writeFileSync(join(other, "feature.txt"), "feature\n");
    const gateFailed = await mergeTask(input(other, await taskIn(other), gated([["false"]])));
    expect(gateFailed.gates).toHaveLength(1);
    expect(gateFailed.result).toMatchObject({ kind: "gate_failed", run: { verdict: "failed", failing: { argv: ["false"], exitCode: 1 } } });
    // The rebase stays: the coder fixes the change on top of main.
    expect(gitIn(other, "merge-base", "--is-ancestor", "main", "HEAD")).toBe("");
    expect(gitIn(repo(), "log", "--format=%s")).toBe("moved\nmain edit\nbase");
  });

  describe("a rebase git's rerere already resolved", () => {
    /**
     * A branch of two commits that each conflict with main on their own file, and resolutions recorded for both by a
     * rebase of a copy of it (`f-resolution` and `h-resolution` the resolved texts). Answers the branch's worktree.
     */
    function recorded(branch: string, fResolution: string, hResolution: string): string {
      gitIn(repo(), "config", "rerere.enabled", "true");
      gitIn(repo(), "config", "rerere.autoupdate", "true");
      writeFileSync(join(repo(), "f.txt"), "f\nbase\n");
      writeFileSync(join(repo(), "h.txt"), "h\nbase\n");
      gitIn(repo(), "add", "-A");
      gitIn(repo(), "commit", "--quiet", "-m", "f and h");
      const worktree = addWorktree(branch);
      writeFileSync(join(worktree, "f.txt"), "f\ntask\n");
      gitIn(worktree, "commit", "--quiet", "-am", "task f");
      writeFileSync(join(worktree, "h.txt"), "h\ntask\n");
      gitIn(worktree, "commit", "--quiet", "-am", "task h");
      writeFileSync(join(repo(), "f.txt"), "f\nmain\n");
      writeFileSync(join(repo(), "h.txt"), "h\nmain\n");
      gitIn(repo(), "commit", "--quiet", "-am", "main f and h");
      // Recording: a copy of the branch rebased by hand, each conflict resolved.
      gitIn(worktree, "branch", `${branch}-copy`);
      const copy = join(scratch, `wt-${caseSerial()}-${branch}-copy`);
      gitIn(repo(), "worktree", "add", "--quiet", copy, `${branch}-copy`);
      const step = (args: string[]) => execFileSync("git", ["-C", copy, ...args], { stdio: "ignore", env: { ...process.env, GIT_EDITOR: "true" } });
      expect(() => step(["rebase", "main"])).toThrow();
      writeFileSync(join(copy, "f.txt"), fResolution);
      step(["add", "f.txt"]);
      expect(() => step(["rebase", "--continue"])).toThrow();
      writeFileSync(join(copy, "h.txt"), hResolution);
      step(["add", "h.txt"]);
      step(["rebase", "--continue"]);
      return worktree;
    }

    test("is continued over every commit, keeps the recorded resolutions and each commit message as it was written", async () => {
      const worktree = recorded("task-rr", "f\nboth\n", "h\nboth\n");
      const message = "task h\n\n#12 stays\n\n\nas do two blank lines";
      gitIn(worktree, "commit", "--quiet", "--amend", "--cleanup=verbatim", "-m", message);
      const task = await taskIn(worktree);

      expect(await rebaseWorktree(runner.run, runner.cleanup, worktree, task.mainBranch)).toBeNull();

      expect(gitIn(worktree, "log", "--format=%s")).toBe("task h\ntask f\nmain f and h\nf and h\nbase");
      expect(readFileSync(join(worktree, "f.txt"), "utf8")).toBe("f\nboth\n");
      expect(readFileSync(join(worktree, "h.txt"), "utf8")).toBe("h\nboth\n");
      expect(gitIn(worktree, "status", "--porcelain")).toBe("");
      expect(gitIn(worktree, "symbolic-ref", "--short", "HEAD")).toBe("task-rr");
      expect(gitIn(worktree, "show", "-s", "--format=%B", "HEAD").trimEnd()).toBe(message);
    });

    test("a recorded resolution with a conflict marker is aborted as before", async () => {
      const worktree = recorded("task-rm", "f\nboth\n", "h\nboth\n");
      // git records no resolution that holds a marker: one is put into the recorded resolution of `f.txt` by hand.
      const cache = join(repo(), ".git", "rr-cache");
      const postimages = readdirSync(cache).map((id) => join(cache, id, "postimage")).filter((path) => readFileSync(path, "utf8") === "f\nboth\n");
      expect(postimages).toHaveLength(1);
      writeFileSync(postimages[0]!, "f\n<<<<<<< ours\nboth\n");
      const task = await taskIn(worktree);
      const head = gitIn(worktree, "rev-parse", "HEAD");

      await expect(rebaseWorktree(runner.run, runner.cleanup, worktree, task.mainBranch)).rejects.toThrow();

      expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(head);
      expect(gitIn(worktree, "status", "--porcelain")).toBe("");
    });
  });

  test("a conflicting rebase that cannot be aborted throws, naming the folder it is open in", async () => {
    const worktree = addWorktree("task-abort");
    writeFileSync(join(worktree, "f.txt"), "task\n");
    gitIn(worktree, "add", "-A");
    gitIn(worktree, "commit", "--quiet", "-m", "task f");
    writeFileSync(join(repo(), "f.txt"), "main\n");
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "main f");
    const task = await taskIn(worktree);
    const failingAbort: Exec = async (argv, options) => {
      const result = await runner.cleanup(argv, options);
      return argv.includes("--abort") ? { ...result, exitCode: 1 } : result;
    };

    await expect(rebaseWorktree(runner.run, failingAbort, worktree, task.mainBranch)).rejects.toThrow(`a rebase still open in ${worktree}`);
  });

  test("a target checked out nowhere is moved by compare-and-swap: no working tree touched, after_merge skipped", async () => {
    const worktree = addWorktree("task-i");
    const task = await taskIn(worktree);
    gitIn(repo(), "commit", "--quiet", "--allow-empty", "-m", "main moved");
    gitIn(repo(), "switch", "--quiet", "-c", "elsewhere");
    writeFileSync(join(worktree, "uv.lock"), "lock\n");
    const config: FactoryConfig = { ...noGates, hooks: { after_create: [], after_merge: [["touch", "hook-ran"]], after_land: [] } };

    const outcome = await mergeTask(input(worktree, task, config));

    expect(mergeData(outcome)).toMatchObject({ ok: true, error: null, depsSynced: false });
    expect(gitIn(repo(), "rev-parse", "main")).toBe(gitIn(worktree, "rev-parse", "HEAD"));
    expect(gitIn(repo(), "log", "--format=%s", "main")).toBe("Task title\nmain moved\nbase");
    expect(gitIn(repo(), "symbolic-ref", "--short", "HEAD")).toBe("elsewhere");
    expect(existsSync(join(repo(), "uv.lock"))).toBe(false);
    expect(existsSync(join(repo(), "hook-ran"))).toBe(false);
    expect(outcome.gates).toEqual([]);
  });

  test("a target checked out in another worktree is fast-forwarded there: its files updated, after_merge skipped", async () => {
    const worktree = addWorktree("task-o");
    const task = await taskIn(worktree);
    gitIn(repo(), "switch", "--quiet", "-c", "elsewhere");
    const other = join(scratch, `wt-${caseSerial()}-main`);
    gitIn(repo(), "worktree", "add", "--quiet", other, "main");
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    writeFileSync(join(worktree, "uv.lock"), "lock\n");
    const config: FactoryConfig = { ...noGates, hooks: { after_create: [], after_merge: [["touch", "hook-ran"]], after_land: [] } };

    const outcome = await mergeTask(input(worktree, task, config));

    expect(mergeData(outcome)).toMatchObject({ ok: true, commit: gitIn(worktree, "rev-parse", "HEAD"), error: null, depsSynced: false });
    expect(gitIn(other, "log", "--format=%s")).toBe("Task title\nbase");
    expect(readFileSync(join(other, "feature.txt"), "utf8")).toBe("feature\n");
    expect(gitIn(other, "status", "--porcelain")).toBe("");
    expect(existsSync(join(other, "hook-ran"))).toBe(false);
    expect(existsSync(join(repo(), "feature.txt"))).toBe(false);
    expect(outcome.gates).toEqual([]);
  });

  for (const where of ["primary checkout", "other worktree"] as const) {
    test(`an untracked file in the ${where} holding the target that the merge would overwrite refuses it: nothing moved`, async () => {
      const worktree = addWorktree("task-q");
      const task = await taskIn(worktree);
      let holder = repo();
      if (where === "other worktree") {
        gitIn(repo(), "switch", "--quiet", "-c", "elsewhere");
        holder = join(scratch, `wt-${caseSerial()}-main`);
        gitIn(repo(), "worktree", "add", "--quiet", holder, "main");
      }
      writeFileSync(join(worktree, "new.txt"), "task version\n");
      writeFileSync(join(holder, "new.txt"), "user work\n");

      const outcome = await mergeTask(input(worktree, task, noGates));

      expect(mergeData(outcome)).toMatchObject({ ok: false, commit: null });
      expect(mergeData(outcome).error).toContain("new.txt");
      expect(readFileSync(join(holder, "new.txt"), "utf8")).toBe("user work\n");
      expect(gitIn(repo(), "log", "--format=%s", "main")).toBe("base");
    });
  }
});

describe("mergeTask: what a merge must not get wrong", () => {

  test("a cancel during the rebase still aborts it, and a retry merges from the task branch", async () => {
    const worktree = addWorktree("task-l");
    const task = await taskIn(worktree);
    writeFileSync(join(repo(), "README.md"), "main version\n");
    gitIn(repo(), "commit", "--quiet", "-am", "main edit");
    writeFileSync(join(worktree, "README.md"), "task version\n");
    // The rebase stops on the conflict, and the cancel arrives before the pipeline can clean up.
    const own = new CommandRunner();
    const exec: Exec = async (argv, options) => {
      const result = await own.run(argv, options);
      if (argv[1] === "rebase") own.cancel();
      return result;
    };

    const cancelled = await mergeTask({ ...input(worktree, task, noGates), exec, cleanup: own.cleanup });

    // Nothing merged: the rebase conflicted (or was killed), no matter how the result reports it.
    expect(cancelled.result.kind).not.toBe("merged");
    expect(existsSync(gitIn(worktree, "rev-parse", "--path-format=absolute", "--git-path", "rebase-merge"))).toBe(false);
    expect(gitIn(worktree, "symbolic-ref", "--short", "HEAD")).toBe("task-l");

    // Retry: the coder moves its work onto main and resolves the conflict by hand.
    gitIn(worktree, "reset", "--quiet", "--soft", "main");
    writeFileSync(join(worktree, "README.md"), "main and task version\n");
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    const retried = await mergeTask(input(worktree, task, noGates));
    expect(mergeData(retried)).toMatchObject({ ok: true, commit: gitIn(repo(), "rev-parse", "HEAD") });
    expect(readFileSync(join(repo(), "feature.txt"), "utf8")).toBe("feature\n");
  });

  test("a rebase in progress at merge start fails the merge and keeps the coder's resolution and edits", async () => {
    const worktree = addWorktree("task-r");
    const task = await taskIn(worktree);
    writeFileSync(join(repo(), "README.md"), "main version\n");
    gitIn(repo(), "commit", "--quiet", "-am", "main edit");
    writeFileSync(join(worktree, "README.md"), "task version\n");
    gitIn(worktree, "commit", "--quiet", "-am", "task edit");
    expect(() => gitIn(worktree, "rebase", "--quiet", "main")).toThrow();
    // The coder resolved the conflict and edited another file, but did not continue the rebase.
    writeFileSync(join(worktree, "README.md"), "resolved\n");
    writeFileSync(join(worktree, "factory.yaml"), "gates: [[true]]\n");

    const outcome = await mergeTask(input(worktree, task, noGates));

    expect(mergeData(outcome).error).toBe("a git operation is in progress in the task checkout (rebase-merge)");
    expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("resolved\n");
    expect(readFileSync(join(worktree, "factory.yaml"), "utf8")).toBe("gates: [[true]]\n");
    expect(gitIn(repo(), "log", "--format=%s", "main")).toBe("main edit\nbase");
  });

  test("protected paths are never committed by the merge; one whose autostash does not apply after the rebase stops it", async () => {
    const worktree = addWorktree("task-pp");
    const protectsFactoryYaml = { ...noGates, protected: ["factory.yaml", ...DEFAULT_PROTECTED] };
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    writeFileSync(join(worktree, "factory.yaml"), "gates: [[task]]\n");
    expect(mergeData(await mergeTask(input(worktree, task, protectsFactoryYaml))).ok).toBe(true);
    expect([gitIn(repo(), "show", "main:feature.txt"), gitIn(repo(), "show", "main:factory.yaml")]).toEqual(["feature", "gates: []"]);

    writeFileSync(join(repo(), "factory.yaml"), "gates: [[main]]\n");
    gitIn(repo(), "commit", "--quiet", "-am", "main gates");
    writeFileSync(join(worktree, "more.txt"), "more\n");
    const stopped = mergeData(await mergeTask(input(worktree, task, protectsFactoryYaml)));
    expect(stopped.ok).toBe(false);
    expect(gitIn(repo(), "log", "-1", "--format=%s", "main")).toBe("main gates");
    // The rebase was undone: the branch at its commit before it, the protected change restored, no stash entry.
    const headBefore = gitIn(worktree, "rev-parse", "HEAD");
    expect(gitIn(worktree, "show", "-s", "--format=%s", "HEAD")).toBe("Task title");
    for (const named of ["task-pp", headBefore, "factory.yaml"]) expect(stopped.error).toContain(named);
    expect(gitIn(worktree, "status", "--porcelain")).toBe("M factory.yaml");
    expect(readFileSync(join(worktree, "factory.yaml"), "utf8")).toBe("gates: [[task]]\n");
    expect(gitIn(worktree, "stash", "list")).toBe("");
  });

  test("a cancel while queued for merge ends the merge: nothing moved, its place in the queue gone", async () => {
    const worktree = addWorktree("task-cq");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    const queue = mergeQueue();
    const ahead = await queue.holdFree();
    // The first wait for the turn is cancelled.
    const own = new CommandRunner();
    const exec: Exec = async (argv, options) => {
      if (argv[0] === "sleep") own.cancel();
      return own.run(argv, options);
    };
    expect(mergeData(await mergeTask({ ...input(worktree, task, noGates), exec, cleanup: own.cleanup })).ok).toBe(false);
    expect(gitIn(repo(), "log", "--format=%s", "main")).toBe("base");
    expect(await queue.look()).toEqual([]);
    expect(await queue.isHeld(ahead!)).toBe(true);
    await queue.release(ahead!);
  });

  test("a worktree that left the task branch is not merged and not reported as merged", async () => {
    const worktree = addWorktree("task-o");
    const task = await taskIn(worktree);
    gitIn(worktree, "switch", "--quiet", "-c", "fix-x");
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    const onOther = await mergeTask(input(worktree, task, noGates));
    expect(mergeData(onOther)).toMatchObject({ ok: false, commit: null, error: "the task checkout is on fix-x, not on task-o" });
    gitIn(worktree, "switch", "--quiet", "--detach");
    const detached = await mergeTask(input(worktree, task, noGates));
    expect(mergeData(detached).error).toBe("the task checkout is on a detached HEAD, not on task-o");
    expect(gitIn(worktree, "status", "--porcelain")).toBe("?? feature.txt");
    expect(gitIn(repo(), "log", "--format=%s")).toBe("base");
  });
});

describe("a commit that reaches the merged branch during its merge", () => {
  const GATES = join("..", "gated");
  /** The commits the gates of `centralWithGate` ran on, oldest first. */
  const gatedCommits = (worktree: string) => readFileSync(join(worktree, `${GATES}-${caseSerial()}`), "utf8").trim().split("\n");
  const commitArrives = (name: string) => `echo late > ${name} && git add ${name} && git commit --quiet -m "late ${name}"`;

  /** A checked-out central branch behind `main`, with a gate that notes the commit it runs on and then runs `script`. */
  async function centralWithGate(script: string, landing: CentralLandingKind): Promise<{ worktree: string; merge: MergeInput }> {
    const worktree = addWorktree("central");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    gitIn(worktree, "add", "-A");
    gitIn(worktree, "commit", "--quiet", "-m", "feat: add feature");
    gitIn(repo(), "commit", "--quiet", "--allow-empty", "-m", "main moves on");
    const config = gated([["sh", "-c", `git rev-parse HEAD >> ${GATES}-${caseSerial()}; ${script}`]]);
    return { worktree, merge: { ...input(worktree, task, config), ...landing, renderFailed: () => undefined } };
  }

  for (const [name, landing] of [
    ["a landing without a ref", planLanding],
    ["a landing with a ref", waveLanding("late")],
  ] as const) {
    test(`${name}: one that arrives during the gates is gated too, then lands`, async () => {
      const { worktree, merge } = await centralWithGate(`test -e late.txt || { ${commitArrives("late.txt")}; }`, landing);

      const outcome = await mergeTask(merge);

      expect(mergeData(outcome).ok).toBe(true);
      const commits = gatedCommits(worktree);
      expect(commits).toHaveLength(2);
      expect(gitIn(repo(), "show", "main:late.txt")).toBe("late");
      // The landed tree is the last gated one, the rendered pages aside.
      expect(gitIn(repo(), "diff", "--name-only", commits[1]!, "main", "--", ":(exclude).docs")).toBe("");
      // The branch stays on its last commit, which landed.
      expect([parentsOf("main")[1], gitIn(worktree, "rev-parse", "HEAD")]).toEqual([commits[1]!, commits[1]!]);
    });

    test(`${name}: one that arrives right before the move stays on its branch`, async () => {
      const { worktree, merge } = await centralWithGate("true", landing);
      const intent = () => void execFileSync("sh", ["-c", commitArrives("late.txt")], { cwd: worktree });

      const outcome = await mergeTask({ ...merge, intent });

      expect(mergeData(outcome).ok).toBe(true);
      const [gatedCommit] = gatedCommits(worktree);
      expect(gitIn(repo(), "diff", "--name-only", gatedCommit!, "main", "--", ":(exclude).docs")).toBe("");
      expect(gitIn(worktree, "log", "-1", "--format=%s")).toBe("late late.txt");
      expect(gitIn(worktree, "rev-parse", "HEAD^")).toBe(gatedCommit!);
      expect(gitIn(worktree, "status", "--porcelain")).toBe("");
    });
  }
});

describe("merges into two target branches", () => {
  /** Ends the second merge's wait in a queue it should not be in, so the test fails instead of hanging. */
  const QUEUE_LIMIT_MS = 3_000;

  /** Merges a change into the branch `release/next`, which `repo` has checked out nowhere. */
  async function mergeIntoRelease(): Promise<MergeOutcome> {
    gitIn(repo(), "branch", "release/next", "main");
    const worktree = addWorktree("for-release");
    writeFileSync(join(worktree, "release.txt"), "release\n");
    const task = { ...(await taskIn(worktree)), mainBranch: "release/next" };
    const deadline = Date.now() + QUEUE_LIMIT_MS;
    return mergeTask({ ...input(worktree, task, noGates), stop: () => Date.now() > deadline });
  }

  for (const [held, blocker] of [
    ["the gates", (script: string[]): Partial<FactoryConfig> => ({ merge_gates: [script] })],
    ["an after_merge hook", (script: string[]): Partial<FactoryConfig> => ({ worktree: true, hooks: { after_create: [], after_merge: [script], after_land: [] } })],
  ] as const) {
    test(`one finishes while ${held} of a merge into the other still run`, async () => {
      const worktree = addWorktree("for-main");
      const task = await taskIn(worktree);
      writeFileSync(join(worktree, "bun.lock"), "lock\n");
      const [started, go] = [join(scratch, `started-${caseSerial()}`), join(scratch, `go-${caseSerial()}`)];
      const script = ["sh", "-c", `touch ${started}; while [ ! -f ${go} ]; do sleep 0.05; done`];
      const first = mergeTask(input(worktree, task, { ...noGates, ...blocker(script) }));
      let second: MergeOutcome;
      let isFirstRunning: boolean;
      try {
        await until(async () => existsSync(started));
        second = await mergeIntoRelease();
        isFirstRunning = await mergeQueue().isHeld(1);
      } finally {
        writeFileSync(go, "");
      }

      expect(mergeData(second)).toMatchObject({ ok: true, commit: gitIn(repo(), "rev-parse", "release/next") });
      expect(isFirstRunning).toBe(true);
      expect(mergeData(await first)).toMatchObject({ ok: true, error: null });
    }, 90_000);
  }
});

/** Runs commands, but a wait in the queue lasts until `ahead` ended instead of the poll interval. */
const waitingFor = (ahead: Promise<unknown>): Exec => async (argv, options) => {
  if (argv[0] !== "sleep") return runner.run(argv, options);
  await ahead;
  return runner.run(["true"], options);
};

describe("merge queue", () => {
  /** The first merge holds the queue's one slot, a merge after it waits in the queue. */
  const isMerging = () => mergeQueue().isHeld(1);
  const waiting = async () => (await mergeQueue().look()).length;
  test("a second merge waits its turn, then rebases onto the first and runs its gates on top of it", async () => {
    const one = addWorktree("queue-one");
    const two = addWorktree("queue-two");
    const [taskOne, taskTwo] = [await taskIn(one, "one"), await taskIn(two, "two")];
    writeFileSync(join(one, "one.txt"), "one\n");
    writeFileSync(join(two, "two.txt"), "two\n");

    // Merge gates apart from the round's run even on an unchanged base: the first holds its turn until the second queues.
    const go = join(scratch, `go-${caseSerial()}`);
    const first = mergeTask(input(one, taskOne, { ...noGates, merge_gates: [["sh", "-c", `while [ ! -f ${go} ]; do sleep 0.05; done`]] }));
    await until(isMerging);
    // Its gate proves the order: it only passes on top of the first merge.
    const second = mergeTask({ ...input(two, taskTwo, gated([["test", "-f", "one.txt"]])), exec: waitingFor(first) });
    await until(async () => (await waiting()) === 1);
    writeFileSync(go, "");

    expect(mergeData(await first)).toMatchObject({ ok: true });
    expect(mergeData(await second)).toMatchObject({ ok: true });
    expect(gitIn(repo(), "log", "--format=%s")).toBe("two\none\nbase");
    expect([await waiting(), await isMerging()]).toEqual([0, false]);
  }, 20_000);

  test("a queued merge that conflicts with the merge ahead of it leaves the queue for the coder", async () => {
    const one = addWorktree("queue-c1");
    const two = addWorktree("queue-c2");
    const [taskOne, taskTwo] = [await taskIn(one, "one"), await taskIn(two, "two")];
    writeFileSync(join(one, "README.md"), "one's version\n");
    writeFileSync(join(two, "README.md"), "two's version\n");

    // Merge gates apart from the round's run even on an unchanged base: the first holds its turn until the second queues.
    const go = join(scratch, `go-${caseSerial()}`);
    const first = mergeTask(input(one, taskOne, { ...noGates, merge_gates: [["sh", "-c", `while [ ! -f ${go} ]; do sleep 0.05; done`]] }));
    await until(isMerging);
    const second = mergeTask({ ...input(two, taskTwo, gated([["true"]])), exec: waitingFor(first) });
    await until(async () => (await waiting()) === 1);
    writeFileSync(go, "");

    expect(mergeData(await first)).toMatchObject({ ok: true });
    const outcome = await second;
    expect(outcome.result).toEqual({ kind: "conflict", files: ["README.md"], stack: null });
    expect(outcome.gates).toEqual([]);
    expect(gitIn(repo(), "log", "--format=%s")).toBe("one\nbase");
    expect([await waiting(), await isMerging()]).toEqual([0, false]);
  });
});

describe("the queue marker of a waiting merge", () => {
  const GATES = [["true"]];
  // Older releases compare this text: only merges with the same one share a gate run.
  for (const [name, gates, text] of [
    ["the full suite", { kind: "full-suite" }, '[[["true"]],false,false]'],
    ["a lone task's gates", { kind: "change", list: GATES, ownTests: false, roundGates: GATES }, '[[["true"]],true,false]'],
    ["a wave task's gates, own tests only", { kind: "change", list: GATES, ownTests: true, roundGates: GATES }, '[[["true"]],true,true]'],
  ] as const) {
    test(`holds as gates the text of ${name}`, async () => {
      const worktree = addWorktree("marked");
      const task = await taskIn(worktree);
      writeFileSync(join(worktree, "feature.txt"), "feature\n");
      const queue = pool<{ gates: string }>({ dir: join(repo(), ".git", "factory-merge-pool", "targets", "main"), size: 1, pollMs: 10 });
      const turn = (await queue.holdFree())!;
      const freed = Promise.withResolvers<void>();

      const merging = mergeTask({ ...input(worktree, task, gated(GATES)), gates, exec: waitingFor(freed.promise) });
      await until(async () => (await queue.look()).length === 1);
      const [waiter] = await queue.look();
      await queue.release(turn);
      freed.resolve();

      expect(waiter!.owner.gates).toBe(text);
      expect(mergeData(await merging).ok).toBe(true);
    });
  }
});

describe("a batch of the merge queue", () => {
  const gateLog = () => join(scratch, `batch-gates-${caseSerial()}`);
  /** The files each gate run of `batchConfig` saw, one line per run. */
  const gateRuns = () => readFileSync(gateLog(), "utf8").trim().split("\n");

  /** Merge gates that log what they see and fail on a tree with `bad.txt`, shared by up to four merges. */
  function batchConfig(rest: Partial<FactoryConfig> = {}): FactoryConfig {
    const gate = ["sh", "-c", `echo $(ls) >> ${gateLog()}; test ! -f bad.txt`];
    return { ...noGates, merge_gates: [gate], render_map: false, merge_batch: 4, ...rest };
  }

  /** The merge of a new branch holding `files`, committed beforehand unless the merge commits its worktree. */
  async function change(name: string, files: Record<string, string>, rest: Partial<MergeInput> = {}): Promise<MergeInput> {
    const worktree = addWorktree(name);
    const task = await taskIn(worktree, name);
    for (const [path, text] of Object.entries(files)) writeFileSync(join(worktree, path), text);
    if (rest.lands !== undefined && rest.lands.kind !== "committed-worktree") {
      gitIn(worktree, "add", "-A");
      gitIn(worktree, "commit", "--quiet", "-m", name);
    }
    return { ...input(worktree, task, batchConfig()), ...rest };
  }

  /** Starts `merges` in order behind a held turn, then lets them go: how each ended. */
  async function runQueued(merges: MergeInput[]): Promise<string[]> {
    const queue = mergeQueue();
    const turn = (await queue.holdFree())!;
    const freed = Promise.withResolvers<void>();
    const running: Promise<MergeOutcome>[] = [];
    for (const merge of merges) {
      running.push(mergeTask({ ...merge, exec: waitingFor(running.at(-1) ?? freed.promise) }));
      await until(async () => (await queue.look()).length === running.length);
    }
    await queue.release(turn);
    freed.resolve();
    return (await Promise.all(running)).map(({ result }) => result.kind);
  }

  test("of landings that write changelog and map and drop acceptance tests each lands on one gate run", async () => {
    const landing = (name: string) =>
      change(name, { [`${name}.txt`]: name, [`${name}.acceptance.txt`]: "" }, {
        config: batchConfig({ render_map: true, changelog: true }),
        ...waveLanding(name),
        acceptanceTests: [`${name}.acceptance.txt`],
        renderFailed: (reason) => { throw new Error(reason); },
        changelog: [{ title: name, text: `- ${name}`, origin: "Factory task" }],
      });

    expect(await runQueued([await landing("one"), await landing("two"), await landing("three")])).toEqual(["merged", "merged", "merged"]);

    expect(gateRuns()).toHaveLength(1);
    const landed = gitIn(repo(), "ls-files").split("\n").filter((path) => !path.startsWith(".docs/"));
    expect(landed).toEqual(["CHANGELOG.md", "README.md", "factory.yaml", "one.txt", "three.txt", "two.txt"]);
  }, 90_000);

  test("is recorded with its merges and verdict, one of wave landings (full suites) told from one of task merges", async () => {
    const wave = `wave-${caseSerial()}`;
    const taskKey = `task-${caseSerial()}`;
    const landWave = (name: string) => change(name, { [`${name}.txt`]: name }, { ...waveLanding(name), recordAs: { kind: "landing", wave, plan: null, task: null, taskId: null } });
    const taskMerge = (name: string, file = `${name}.txt`) => change(name, { [file]: name }, { recordAs: { kind: "merge", wave: null, plan: null, task: taskKey, taskId: null } });

    expect(await runQueued([await landWave("one"), await landWave("two")])).toEqual(["merged", "merged"]);
    expect(await runQueued([await taskMerge("three"), await taskMerge("broken", "bad.txt")])).toEqual(["merged", "gate_failed"]);

    const { gates } = await readRunFacts("all");
    const batches = gates.filter((gate) => gate.kind === "merge_batch" && (gate.wave === wave || gate.task === taskKey));
    // The rule at `GateFact.merges`.
    const told = batches.map(({ task, wave, plan, merges, passed }) => ({ isFullSuite: task === null && (wave !== null || plan !== null), merges, passed }));
    expect(told).toEqual([{ isFullSuite: true, merges: 2, passed: true }, { isFullSuite: false, merges: 2, passed: false }]);
  }, 90_000);
});

describe("the cores of mergeTask's gates", () => {
  /**
   * Runs `body` with a core budget of its own, the test process holding none: six cores, of which a check books 2, a
   * probe 4. A suite would book all six, so the machine's real browsers count nothing.
   */
  async function withOwnBudget(body: () => Promise<void>): Promise<void> {
    const saved = { ...process.env };
    const agentDir = join(scratch, `agent-${caseSerial()}`);
    mkdirSync(agentDir);
    setMachine({ cores: 6, reserved: 0, suiteCores: 6 }, agentDir);
    process.env.PI_CODING_AGENT_DIR = agentDir;
    delete process.env.FACTORY_SLOT_HELD;
    try {
      await body();
    } finally {
      restoreEnv(saved);
    }
  }

  /** A task worktree whose target moved since its round, so its merge gates are not skipped. */
  async function movedTask(branch: string): Promise<{ worktree: string; task: Task }> {
    const worktree = addWorktree(branch);
    const task = await taskIn(worktree);
    gitIn(repo(), "commit", "--quiet", "--allow-empty", "-m", "moved");
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    return { worktree, task };
  }

  test("a command of `gates` runs while a holder leaves no cores for a test run", async () => {
    await withOwnBudget(async () => {
      const { worktree, task } = await movedTask("task-q1");
      const ran = join(scratch, `ran-${caseSerial()}`);
      const typeCheck = ["touch", ran];
      const mergeWhileHeld: Exec = async (argv, options) => {
        const outcome = await mergeTask(input(worktree, task, gated([typeCheck])));
        expect(mergeData(outcome).ok).toBe(true);
        expect(existsSync(ran)).toBe(true);
        return runner.run(argv, options);
      };

      const holder = await runBooked(["true"], { use: "probe", by: "agent" }, { cwd: scratch, exec: mergeWhileHeld });

      expect(holder.exitCode).toBe(0);
    });
  });

  test("a command of `gates` gets the cores of a check, every other command those of a probe", async () => {
    await withOwnBudget(async () => {
      const { worktree, task } = await movedTask("task-q2");
      const record = (name: string) => ["sh", "-c", `echo "$FACTORY_SLOT_HELD $FACTORY_TEST_JOBS" > ${join(scratch, `${name}-${caseSerial()}`)}`];
      const typeCheck = record("types");
      const suite = record("suite");

      const outcome = await mergeTask(input(worktree, task, gated([typeCheck], { merge_gates: [typeCheck, suite] })));

      expect(mergeData(outcome).ok).toBe(true);
      const seen = (name: string) => readFileSync(join(scratch, `${name}-${caseSerial()}`), "utf8").trim();
      expect([seen("types"), seen("suite")]).toEqual(["1 2", "1 4"]);
    });
  });
});

/** A commit K on `main`'s tip holding a predecessor's `pred.txt`, not on `main`, and a task worktree created from it. */
function stackedWorktree(branch: string): { worktree: string; stack: string } {
  writeFileSync(join(repo(), "pred.txt"), "one\n");
  gitIn(repo(), "add", "pred.txt");
  const tree = gitIn(repo(), "write-tree");
  gitIn(repo(), "reset", "--quiet");
  rmSync(join(repo(), "pred.txt"));
  const stack = gitIn(repo(), "commit-tree", tree, "-p", "main", "-m", "factory: stack");
  const worktree = join(scratch, `wt-${caseSerial()}-${branch}`);
  gitIn(repo(), "worktree", "add", "--quiet", "-b", branch, worktree, stack);
  return { worktree, stack };
}

/** `main` takes the predecessor's change in its own form: `pred.txt` with one more line. */
function landPredecessor(): void {
  writeFileSync(join(repo(), "pred.txt"), "one\ntwo\n");
  gitIn(repo(), "add", "pred.txt");
  gitIn(repo(), "commit", "--quiet", "-m", "predecessor");
}

describe("a conflict task", () => {
  /** `main` and `source` both changed README.md, `source` its protected factory.yaml and noted.ts, whose note is stale since, too; the task's worktree holds their merge with markers. */
  async function conflictWorktree() {
    commitOnMain("noted.ts", "/** Noted. */\nexport const n = 1;\n");
    const store = { store: await repoStoreName(repo()) };
    const { contentHash } = await readNote(repo(), "noted.ts", store);
    await writeNote({ ...store, repositoryDir: repo(), path: "noted.ts", contentHash: contentHash!, author: { role: "coder", id: "t" }, summary: "Noted.", description: "", consumes: [], provides: [] });
    gitIn(repo(), "checkout", "--quiet", "-b", "source");
    writeFileSync(join(repo(), "README.md"), "source\n");
    writeFileSync(join(repo(), "noted.ts"), "/** Noted. */\nexport const n = 2;\n");
    writeFileSync(join(repo(), "factory.yaml"), "gates: []\nmerge_gates: []\n");
    gitIn(repo(), "commit", "--quiet", "-am", "source's change");
    gitIn(repo(), "checkout", "--quiet", "main");
    commitOnMain("README.md", "main\n");
    const mergesIn = gitIn(repo(), "rev-parse", "source");
    const start = await mergeWithMarkers(runner.run, repo(), gitIn(repo(), "rev-parse", "main"), mergesIn);
    const worktree = join(scratch, `wt-${caseSerial()}-conflict`);
    gitIn(repo(), "worktree", "add", "--quiet", "-b", "conflict", worktree, start.commit);
    const task: Task = { ...(await taskIn(worktree)), mergesIn };
    return { worktree, task, mergesIn };
  }
  const commitOnMain = (file: string, text: string): void => {
    writeFileSync(join(repo(), file), text);
    gitIn(repo(), "add", file);
    gitIn(repo(), "commit", "--quiet", "-m", `main's ${file}`);
  };
  const changedPaths = async (root: string, task: Task) => (await treeDiff(runner.run, root, await taskBase(runner.run, root, task), await snapshotTree(runner.run, root))).paths;

  test("its own change stays its resolution after main moved and a gate failed; its commit then names what it merged in", async () => {
    const { worktree, task, mergesIn } = await conflictWorktree();
    writeFileSync(join(worktree, "README.md"), "both\n");
    commitOnMain("other.txt", "other\n");
    const mainTip = gitIn(repo(), "rev-parse", "main");

    const judgedPaths = join(scratch, `judged-${caseSerial()}`);
    const failed = await mergeTask(input(worktree, task, gated([["sh", "-c", `cp "$FACTORY_CHANGED" ${judgedPaths}; exit 1`]])));
    expect(failed.result.kind).toBe("gate_failed");
    expect(readFileSync(judgedPaths, "utf8")).toBe("README.md\n");
    expect(gitIn(worktree, "merge-base", "HEAD", "main")).toBe(mainTip);
    expect(await changedPaths(worktree, task)).toEqual(["README.md"]);

    const outcome = await mergeTask({ ...input(worktree, task, noGates), renderFailed: (reason) => { throw new Error(reason); } });
    expect(outcome.result.kind).toBe("merged");
    expect(parentsOf("main")).toEqual([mainTip, mergesIn]);
    expect([gitIn(repo(), "show", "main:README.md"), gitIn(repo(), "show", "main:other.txt")]).toEqual(["both", "other"]);
    // The render is folded into that commit.
    expect(gitIn(repo(), "ls-tree", "-r", "--name-only", "main").split("\n")).toContain(".docs/module-map.md");
  });

  test("markers its coder left untouched stop the merge", async () => {
    const { worktree, task } = await conflictWorktree();
    const mainTip = gitIn(repo(), "rev-parse", "main");
    expect(await changedPaths(worktree, task)).toEqual([]);
    const outcome = await mergeTask(input(worktree, task, noGates));
    expect(outcome.result).toEqual({ kind: "conflict_markers", files: ["README.md"] });
    expect(gitIn(repo(), "rev-parse", "main")).toBe(mainTip);
  });

  test("a resolution that leaves main's files as they were still makes git take the commit for merged", async () => {
    const { worktree, task, mergesIn } = await conflictWorktree();
    gitIn(worktree, "checkout", "--quiet", "main", "--", ".");
    commitOnMain("other.txt", "other\n");
    const mainTip = gitIn(repo(), "rev-parse", "main");
    const outcome = await mergeTask(input(worktree, task, noGates));
    expect(outcome.result.kind).toBe("merged");
    expect(parentsOf("main")).toEqual([mainTip, mergesIn]);
  });
});

describe("a task on a stack commit", () => {
  test("taskBase of src/base/git.ts answers the stack commit only while the branch sits on it off the target", async () => {
    const onTarget = addWorktree("on-target");
    const onTargetTask = await taskIn(onTarget);
    const { worktree: stacked, stack } = stackedWorktree("stacked");
    const stackedTask = { ...(await taskIn(stacked)), baseSha: stack };
    const { worktree: rebased, stack: rebasedStack } = stackedWorktree("rebased");
    const rebasedTask = { ...(await taskIn(rebased)), baseSha: rebasedStack };
    gitIn(rebased, "reset", "--quiet", "--hard", "main");
    const mainTip = gitIn(repo(), "rev-parse", "main");

    const cases: [Task, string, string][] = [
      [onTargetTask, onTarget, mainTip],
      [stackedTask, stacked, stack],
      [rebasedTask, rebased, mainTip],
    ];
    for (const [task, root, expected] of cases) expect(await taskBase(runner.run, root, task)).toBe(expected);
  });

  test("mergeTask lands only the task's own change on the target, off its stack commit", async () => {
    const { worktree, stack } = stackedWorktree("task-s");
    const task = { ...(await taskIn(worktree)), baseSha: stack };
    writeFileSync(join(worktree, "own.txt"), "own\n");
    landPredecessor();
    const formerTip = gitIn(repo(), "rev-parse", "main");

    const outcome = await mergeTask(input(worktree, task, noGates));

    expect(outcome.result.kind).toBe("merged");
    expect(gitIn(repo(), "rev-parse", "main^")).toBe(formerTip);
    expect(gitIn(repo(), "diff", "--name-only", "main^", "main")).toBe("own.txt");
    expect(gitIn(repo(), "merge-base", stack, "main")).not.toBe(stack);
    expect(gitIn(repo(), "show", "main:pred.txt")).toBe("one\ntwo");
  });

  test("a stacked branch with merge commits is not replayed: its resolution lands, nothing of the stack", async () => {
    const { worktree, stack } = stackedWorktree("stacked-merge");
    const task = { ...(await taskIn(worktree)), baseSha: stack };
    writeFileSync(join(worktree, "README.md"), "own version\n");
    gitIn(worktree, "commit", "--quiet", "-am", "feat: own edit");
    landPredecessor();
    writeFileSync(join(repo(), "README.md"), "main version\n");
    gitIn(repo(), "commit", "--quiet", "-am", "main edit");
    expect(() => gitIn(worktree, "merge", "--quiet", "main")).toThrow();
    writeFileSync(join(worktree, "README.md"), "resolved\n");
    gitIn(worktree, "checkout", "--theirs", "pred.txt");
    gitIn(worktree, "commit", "--quiet", "-am", "Merge main into stacked-merge");
    const tip = gitIn(worktree, "rev-parse", "HEAD");
    const target = gitIn(repo(), "rev-parse", "main");

    const outcome = await mergeTask({ ...input(worktree, task, noGates), ...waveLanding("stacked") });

    expect(mergeData(outcome).ok).toBe(true);
    // Not replayed: the ref keeps the branch's tip.
    expect(gitIn(repo(), "rev-parse", "refs/factory/waves/stacked")).toBe(tip);
    expect(gitIn(repo(), "show", "main:README.md")).toBe("resolved");
    expect(gitIn(repo(), "diff", "--name-only", target, "main")).toBe("README.md");
  });

  test("a stacked branch holding its target keeps its deletion of a file both the stack and the target changed", async () => {
    const lines = (first: string, last: string) => [first, ..."2345678", last, ""].join("\n");
    const commitFile = (root: string, file: string, content: string) => {
      writeFileSync(join(root, file), content);
      gitIn(root, "add", "-A");
      gitIn(root, "commit", "--quiet", "-m", `edit ${file}`);
      return gitIn(root, "rev-parse", "HEAD");
    };
    commitFile(repo(), "long.txt", lines("1", "9"));
    const worktree = addWorktree("stacked-delete");
    commitFile(worktree, "proof.test.ts", "proof\n");
    const stack = commitFile(worktree, "long.txt", lines("1", "stack"));
    const task = { ...(await taskIn(worktree)), baseSha: stack };
    gitIn(worktree, "rm", "--quiet", "long.txt");
    gitIn(worktree, "commit", "--quiet", "-m", "feat: drop long.txt");
    const target = commitFile(repo(), "long.txt", lines("main", "9"));
    expect(() => gitIn(worktree, "merge", "--quiet", "main")).toThrow();
    gitIn(worktree, "rm", "--quiet", "long.txt");
    gitIn(worktree, "commit", "--quiet", "-m", "Merge main into stacked-delete");

    const outcome = await mergeTask({ ...input(worktree, task, noGates), ...waveLanding("dropped") });

    expect(mergeData(outcome).ok).toBe(true);
    expect(gitIn(repo(), "diff", "--name-status", target, "main")).toBe("D\tlong.txt");
  });

  test("a stacked task whose coder merged the target lands only its own change", async () => {
    const { worktree, stack } = stackedWorktree("task-sm");
    const task = { ...(await taskIn(worktree)), baseSha: stack };
    writeFileSync(join(worktree, "own.txt"), "own\n");
    gitIn(worktree, "add", "-A");
    gitIn(worktree, "commit", "--quiet", "-m", "feat: own");
    writeFileSync(join(repo(), "other.txt"), "other\n");
    gitIn(repo(), "add", "-A");
    gitIn(repo(), "commit", "--quiet", "-m", "main moves on");
    gitIn(worktree, "merge", "--quiet", "--no-edit", "main");
    landPredecessor();

    const outcome = await mergeTask(input(worktree, task, noGates));

    expect(outcome.result.kind).toBe("merged");
    expect(gitIn(repo(), "diff", "--name-only", "main^", "main")).toBe("own.txt");
    expect(gitIn(repo(), "show", "main:pred.txt")).toBe("one\ntwo");
  });

  test("a conflict of a stacked task is aborted and leaves it on its stack commit", async () => {
    const { worktree, stack } = stackedWorktree("task-sc");
    const task = { ...(await taskIn(worktree)), baseSha: stack };
    writeFileSync(join(worktree, "pred.txt"), "one\nthree\n");
    landPredecessor();
    const tip = gitIn(repo(), "rev-parse", "main");

    const outcome = await mergeTask(input(worktree, task, noGates));

    expect(outcome.result).toEqual({ kind: "conflict", files: ["pred.txt"], stack });
    expect(existsSync(join(gitIn(worktree, "rev-parse", "--absolute-git-dir"), "rebase-merge"))).toBe(false);
    expect(gitIn(worktree, "merge-base", "--is-ancestor", stack, "HEAD")).toBe("");
    expect(gitIn(repo(), "rev-parse", "main")).toBe(tip);
  });
});

describe("mergeTask: the module map rendered into a landing on the target", () => {
  /** A worktree whose branch holds `app.ts` in a commit of its own author; as a merge: main moved on and merged in. */
  async function landingBranch(isMerge: boolean): Promise<{ worktree: string; task: Task; tip: string }> {
    const worktree = addWorktree("central");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "app.ts"), "export const app = 1;\n");
    gitIn(worktree, "add", "app.ts");
    gitIn(worktree, "-c", "user.name=Lander", "-c", "user.email=lander@test.invalid", "commit", "--quiet", "--date=2020-01-02T03:04:05+0100", "-m", "feat: add app\n\nWith a body.");
    if (isMerge) {
      writeFileSync(join(repo(), "other.txt"), "other\n");
      gitIn(repo(), "add", "other.txt");
      gitIn(repo(), "commit", "--quiet", "-m", "main moves on");
      gitIn(worktree, "-c", "user.name=Lander", "-c", "user.email=lander@test.invalid", "merge", "--quiet", "--no-edit", "main");
    }
    return { worktree, task, tip: gitIn(worktree, "rev-parse", "HEAD") };
  }
  const landedFields = (rev: string) => gitIn(repo(), "show", "-s", "--format=%P%n%an%n%ae%n%ad%n%B", rev);
  const treeOf = (rev: string) => gitIn(repo(), "rev-parse", `${rev}^{tree}`);
  const landedPaths = (rev: string) => gitIn(repo(), "ls-tree", "-r", "--name-only", rev).split("\n");

  /** Lands `landingBranch`'s one commit as it is, as a task's or a workspace's. */
  const oneCommitLanding: Pick<MergeInput, "lands"> = {
    lands: { kind: "committed-worktree", message: { title: "feat: add app", body: "With a body." } },
  };

  for (const [kind, isMerge, landing] of [
    ["one commit", false, oneCommitLanding],
    ["a branch holding a merge", true, waveLanding("mapped")],
  ] as const) {
    test(`a landing of ${kind} lands as one commit holding .docs, its gates run once before the render`, async () => {
      const { worktree, task, tip } = await landingBranch(isMerge);
      const before = gitIn(repo(), "rev-parse", "main");
      const gateTree = join(worktree, "..", `gate-tree-${caseSerial()}`);
      const config = { ...noGates, merge_gates: [["sh", "-c", `git rev-parse 'HEAD^{tree}' > ${gateTree}`]] };
      const failures: string[] = [];

      const outcome = await mergeTask({ ...input(worktree, task, { ...config, gates: [["true"]] }), ...landing, renderFailed: (reason) => failures.push(reason) });

      const landed = gitIn(repo(), "rev-parse", "main");
      expect(mergeData(outcome)).toMatchObject({ ok: true, commit: landed });
      expect(failures).toEqual([]);
      expect(landed).not.toBe(tip);
      // One commit keeps its parents, author and message.
      if (isMerge) expect(parentsOf(landed)).toEqual([before, tip]);
      else expect(landedFields(landed)).toBe(landedFields(tip));
      expect(landedPaths(landed)).toContain(".docs/module-map.md");
      expect(outcome.gates).toHaveLength(1);
      expect(readFileSync(gateTree, "utf8").trim()).toBe(gitIn(repo(), "rev-parse", `${tip}^{tree}`));
      // The one commit's branch follows its render, a branch that was merged stays.
      expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(isMerge ? tip : landed);
      expect(gitIn(worktree, "status", "--porcelain")).toBe("");
    });
  }

  describe("with changelog entries", () => {
    const entry = { title: "feat: add app", text: "- You can open the app", origin: "Factory task" };
    const withChangelog = { ...noGates, render_map: false, changelog: true };
    const logged = async () => renderChangelog(await repoStoreName(repo()), 10);
    const landWith = (worktree: string, task: Task, config: FactoryConfig, rest: Partial<MergeInput> = {}) =>
      mergeTask({ ...input(worktree, task, config), ...waveLanding("logged"), renderFailed: () => undefined, changelog: [entry], ...rest });

    test("the entry lands in the commit's CHANGELOG.md and, with its commit, in the log", async () => {
      const { worktree, task, tip } = await landingBranch(false);

      const outcome = await landWith(worktree, task, withChangelog);

      const landed = gitIn(repo(), "rev-parse", "main");
      expect(mergeData(outcome)).toMatchObject({ ok: true, commit: landed });
      expect(parentsOf(landed)[1]).toBe(tip);
      expect(gitIn(repo(), "show", "main:CHANGELOG.md")).toContain("## feat: add app\n\n*Factory task*\n\n- You can open the app");
      expect(await logged()).toContain(landed.slice(0, 8));
      expect(gitIn(worktree, "status", "--porcelain")).toBe("");
    });

    test("a plan landing on an unmoved target gets it and .docs in its merge commit", async () => {
      const { worktree, task, tip } = await landingBranch(false);

      const outcome = await landWith(worktree, task, { ...withChangelog, render_map: true }, planLanding);

      expect(mergeData(outcome)).toMatchObject({ ok: true, commit: gitIn(repo(), "rev-parse", "main") });
      expect(parentsOf("main")[1]).toBe(tip);
      const rendered = gitIn(repo(), "diff", "--name-only", tip, "main").split("\n");
      expect(rendered.filter((path) => !path.startsWith(".docs/"))).toEqual(["CHANGELOG.md"]);
      expect(rendered).toContain(".docs/module-map.md");
    });

    test("render_map: false and changelog: false land the branch's tree as it is but log the entry", async () => {
      const { worktree, task, tip } = await landingBranch(false);

      await landWith(worktree, task, { ...withChangelog, changelog: false });

      expect(treeOf("main")).toBe(treeOf(tip));
      expect(await logged()).toContain("- You can open the app");
    });

    test("a landing on another branch than the default one gets no entry, in no file and no log", async () => {
      const { worktree, task, tip } = await landingBranch(false);
      gitIn(repo(), "branch", "develop", "main");

      const outcome = await landWith(worktree, { ...task, mainBranch: "develop" }, withChangelog);

      expect(mergeData(outcome)).toMatchObject({ ok: true, commit: gitIn(repo(), "rev-parse", "develop") });
      expect(treeOf("develop")).toBe(treeOf(tip));
      expect(await logged()).not.toContain("You can open the app");
    });

    test("a CHANGELOG.md the factory did not start stays as it is and is reported, the change lands", async () => {
      writeFileSync(join(repo(), "CHANGELOG.md"), "# Ours\n");
      gitIn(repo(), "add", "-A");
      gitIn(repo(), "commit", "--quiet", "-m", "docs: changelog");
      const { worktree, task, tip } = await landingBranch(false);
      const failures: string[] = [];

      await landWith(worktree, task, withChangelog, { renderFailed: (reason) => failures.push(reason) });

      expect(treeOf("main")).toBe(treeOf(tip));
      expect(gitIn(repo(), "show", "main:CHANGELOG.md")).toBe("# Ours");
      expect(failures).toHaveLength(1);
    });
  });

  test("a merge that is no landing on the target (a wave's or a wave task's) renders nothing", async () => {
    const { worktree, task, tip } = await landingBranch(false);

    const outcome = await mergeTask({ ...input(worktree, task, noGates), ...waveLanding("plain") });

    expect(mergeData(outcome).commit).toBe(gitIn(repo(), "rev-parse", "main"));
    expect(treeOf("main")).toBe(treeOf(tip));
  });

  test("a render that changes nothing lands the commit as it is", async () => {
    const first = await landingBranch(false);
    await mergeTask({ ...input(first.worktree, first.task, noGates), ...waveLanding("first"), renderFailed: () => undefined });
    const worktree = addWorktree("next");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "app.ts"), "export const app = 2;\n");
    gitIn(worktree, "commit", "--quiet", "-am", "fix: app");
    const tip = gitIn(worktree, "rev-parse", "HEAD");

    const lands = { kind: "committed-worktree" as const, message: { title: "fix: app", body: "" } };
    const outcome = await mergeTask({ ...input(worktree, task, noGates), lands, renderFailed: () => undefined });

    expect(mergeData(outcome).commit).toBe(tip);
    expect(gitIn(repo(), "rev-parse", "main")).toBe(tip);
  });

  test("a render that fails lands the commit without it and tells why", async () => {
    const worktree = addWorktree("task-r");
    const task = await taskIn(worktree);
    writeFileSync(join(worktree, "feature.txt"), "feature\n");
    // An uncommitted protected page the render would overwrite: its checkout refuses.
    mkdirSync(join(worktree, ".docs"));
    writeFileSync(join(worktree, ".docs", "module-map.md"), "local\n");
    const config = { ...noGates, protected: [...DEFAULT_PROTECTED, ".docs/**"] };
    const failures: string[] = [];

    const outcome = await mergeTask({ ...input(worktree, task, config), renderFailed: (reason) => failures.push(reason) });

    expect(mergeData(outcome).ok).toBe(true);
    expect(failures).toHaveLength(1);
    expect(landedPaths("main")).not.toContain(".docs/module-map.md");
    expect(gitIn(repo(), "log", "--format=%s", "main")).toBe(`${task.title}\nbase`);
    expect(readFileSync(join(worktree, ".docs", "module-map.md"), "utf8")).toBe("local\n");
  });
});
