/**
 * Landing a central branch (`land.ts`) in a real git repository: what each value of `landsAs` makes of its commits and
 * what `landingGates` lets a landing skip and asks of its push. The rules all kinds share are in `kinds.test.ts`.
 */
import { describe, expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { readNote, repoStoreName, writeNote } from "memory-store/repo-map";
import { factoryGit, git } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { commit } from "../wave/wave-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";
import { commitOnCentral, landingOf, makeCentral, makeCentralWithWork } from "./central-test-kit.ts";
import type { CentralKind } from "./central.ts";
import { followLanding, landCentral } from "./land.ts";

useInProcessRunners();
useCoreFixture();

/** The parents the factory's git sees. */
const parentsOf = (repo: string, revision: string): string[] => factoryGit(repo, "show", "-s", "--format=%P", revision).split(" ");

const newCommits = (repo: string, since: string): string[] => git(repo, "log", "--format=%s", `${since}..main`).split("\n");

describe("landCentral", () => {
  const COLLECTING_KINDS = ["plan", "wave"] as const;

  test.each(COLLECTING_KINDS)("a %s lands as a commit on the target's former tip that the factory takes for the merge of its own last commit", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentralWithWork(kind, repo);
    const [before, tip] = [git(repo, "rev-parse", "main"), git(repo, "rev-parse", central.branch)];

    const { result } = await landCentral(central, await landingOf(central));

    expect(result).toMatchObject({ kind: "merged", merge: { commit: git(repo, "rev-parse", "main") } });
    expect(parentsOf(repo, "main")).toEqual([before, tip]);
    expect(git(repo, "rev-parse", central.branch)).toBe(tip);
    expect(newCommits(repo, before)).toEqual(["feat: landed"]);
    // The map is rendered into the landed commit itself.
    expect(git(repo, "diff", "--name-only", tip, "main")).toContain(".docs/module-map.md");
  });

  test.each(COLLECTING_KINDS)("a %s behind its target gets it merged in, none of its commits rewritten", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentralWithWork(kind, repo);
    const landing = await landingOf(central);
    const tip = git(repo, "rev-parse", central.branch);
    const targetTip = commit(repo, "main.txt", "main\n", "feat: main.txt");

    await landCentral(central, landing);

    const [formerTarget, lastCommit] = parentsOf(repo, "main");
    expect(formerTarget).toBe(targetTip);
    expect(parentsOf(repo, lastCommit)).toEqual([tip, targetTip]);
  });

  test.each(COLLECTING_KINDS)("a %s whose files the target holds already lands with a commit too", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentralWithWork(kind, repo);
    const landing = await landingOf(central);
    // The target has the branch's change by another way.
    commit(repo, "c.txt", "c\n", "feat: c.txt");
    const targetTip = commit(repo, "b.txt", "b\n", "feat: b.txt");

    const { result } = await landCentral(central, { ...landing, config: { ...landing.config, render_map: false } });

    expect(result).toMatchObject({ kind: "merged", merge: { commit: git(repo, "rev-parse", "main"), files: 0 } });
    expect(parentsOf(repo, "main")).toEqual([targetTip, git(repo, "rev-parse", central.branch)]);
  });

  test.each(COLLECTING_KINDS)("a %s whose last commit is the target's tip lands as a commit on that tip alone", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);
    const targetTip = git(repo, "rev-parse", "main");

    const { result } = await landCentral(central, await landingOf(central));

    expect(result).toMatchObject({ kind: "merged", merge: { commit: git(repo, "rev-parse", "main") } });
    expect(parentsOf(repo, "main")).toEqual([targetTip]);
  });

  test("a map note written since the last landing is on the rendered pages after the next landing of unrelated work", async () => {
    const repo = makeRepo();
    const renderedMap = () => git(repo, "show", "main:.docs/module-map.md");
    const first = await makeCentralWithWork("wave", repo);
    const firstLanding = await landingOf(first);
    await landCentral(first, firstLanding);
    git(repo, "worktree", "remove", "--force", firstLanding.root!);
    const summary = "Holds the text every test repository starts with";
    expect(renderedMap()).not.toContain(summary);
    const store = await repoStoreName(repo);
    const { contentHash } = await readNote(repo, "a.txt", { store });
    await writeNote({ store, repositoryDir: repo, path: "a.txt", contentHash: contentHash!, author: { role: "coder", id: "task-1" }, summary, description: "", consumes: [], provides: [] });
    const second = await makeCentral("wave", repo);
    commitOnCentral(second, "unrelated.txt", "unrelated\n");

    await landCentral(second, await landingOf(second));

    expect(renderedMap()).toContain(summary);
  });

  test("a chat lands as one commit that holds its uncommitted changes", async () => {
    const repo = makeRepo();
    const central = await makeCentralWithWork("chat", repo);
    const before = git(repo, "rev-parse", "main");
    writeFileSync(join(central.worktree!, "open.txt"), "open\n");

    await landCentral(central, await landingOf(central));

    expect(newCommits(repo, before)).toEqual(["feat: landed"]);
    expect(git(repo, "show", "main:open.txt")).toBe("open");
  });

  test("the merge gates do not run again on the proven commit", async () => {
    const repo = makeRepo();
    commit(repo, "factory.yaml", 'gates: []\nmerge_gates: [["false"]]\n', "chore: a gate that fails");
    const central = await makeCentralWithWork("plan", repo);
    const provenCommit = git(repo, "rev-parse", central.branch);

    const { result } = await landCentral(central, { ...(await landingOf(central)), provenCommit });

    expect(result.kind).toBe("merged");
  });

  test("only a kind on blocking gates may skip them", async () => {
    const repo = makeRepo();
    const central = await makeCentralWithWork("plan", repo);
    const before = git(repo, "rev-parse", "main");

    await expect(landCentral(central, { ...(await landingOf(central)), skipsGates: true })).rejects.toThrow();

    expect(git(repo, "rev-parse", "main")).toBe(before);
  });
});

describe("followLanding of a landing another host's landing beat", () => {
  /** Gives `repo` an upstream; answers how another host lands `theirs.txt` there. */
  function trackRemote(repo: string): { remote: string; landElsewhere: () => string } {
    const [remote, other] = [join(dirname(repo), "remote.git"), join(dirname(repo), "other-host")];
    git(repo, "clone", "--quiet", "--bare", repo, remote);
    git(repo, "remote", "add", "origin", remote);
    git(repo, "fetch", "--quiet", "origin");
    git(repo, "branch", "--quiet", "--set-upstream-to=origin/main", "main");
    const landElsewhere = () => {
      git(repo, "clone", "--quiet", "--branch", "main", remote, other);
      const theirs = commit(other, "theirs.txt", "theirs\n", "feat: theirs.txt");
      git(other, "push", "--quiet", "origin", "main");
      return theirs;
    };
    return { remote, landElsewhere };
  }

  const PASSES = '[["true"]]';
  const FAILS = '[["false"]]';
  const FAILS_TOGETHER = "[[sh, -c, 'test ! -e theirs.txt']]";
  /** Fails when asked for a selection by changed paths. */
  const RUNS_IN_FULL = "[[sh, -c, 'test -z \"$FACTORY_BASE$FACTORY_CHANGED\"']]";

  interface PushCase {
    kind: CentralKind;
    gates: string;
    task_gates: string;
    merge_gates: string;
    skipsGates?: boolean;
    isPushed: boolean;
  }
  const pushCases: [name: string, PushCase][] = [
    ["a plan's is refused by merge_gates alone", { kind: "plan", gates: PASSES, task_gates: PASSES, merge_gates: FAILS_TOGETHER, isPushed: false }],
    ["a wave's is refused by merge_gates alone", { kind: "wave", gates: PASSES, task_gates: PASSES, merge_gates: FAILS_TOGETHER, isPushed: false }],
    ["a plan's is pushed on its full merge_gates", { kind: "plan", gates: FAILS, task_gates: FAILS, merge_gates: RUNS_IN_FULL, isPushed: true }],
    ["a wave's is pushed on its full merge_gates", { kind: "wave", gates: FAILS, task_gates: FAILS, merge_gates: RUNS_IN_FULL, isPushed: true }],
    ["a workspace's is refused by task_gates", { kind: "chat", gates: PASSES, task_gates: FAILS_TOGETHER, merge_gates: PASSES, isPushed: false }],
    ["a workspace's is pushed on task_gates", { kind: "chat", gates: FAILS, task_gates: PASSES, merge_gates: FAILS, isPushed: true }],
    ["a workspace's that skipped its gates is pushed without any", { kind: "chat", gates: FAILS, task_gates: FAILS, merge_gates: FAILS, skipsGates: true, isPushed: true }],
  ];
  test.each(pushCases)("with gates_at_task_merge: false %s", async (_name, { kind, gates, task_gates, merge_gates, skipsGates, isPushed }) => {
    const repo = makeRepo();
    const config = `render_map: false\ngates_at_task_merge: false\ngates: ${gates}\ntask_gates: ${task_gates}\nmerge_gates: ${merge_gates}\n`;
    commit(repo, "factory.yaml", config, "chore: gates");
    const { remote, landElsewhere } = trackRemote(repo);
    const central = await makeCentralWithWork(kind, repo);
    const landing = await landingOf(central);
    const { result } = await landCentral(central, { ...landing, skipsGates });
    expect(result.kind).toBe("merged");
    const landed = git(repo, "rev-parse", "main");
    const theirs = landElsewhere();

    const push = await followLanding(central, landed, { config: landing.config, env: process.env, skipsGates });

    expect(push?.error === null).toBe(isPushed);
    const pushed = git(remote, "rev-parse", "main");
    expect(git(repo, "rev-parse", "main")).toBe(isPushed ? pushed : landed);
    if (isPushed) expect(parentsOf(repo, pushed)).toEqual([landed, theirs]);
    else expect(pushed).toBe(theirs);
  });
});
