/**
 * A wave without a plan lands as one commit (`wave-review.ts` `merge`, `landing-commit.ts` `cleanLandingCommits`), over real git repos in a
 * temp dir: the wave's tasks are records whose sessions say `done`, their work commits on the wave's central branch,
 * whose final review is recorded as approved.
 */
import { describe, expect } from "bun:test";
import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { appendWaveEvent, readWave } from "./wave-store.ts";
import { readLandedCommit } from "../base/landed-commits.ts";
import { factoryHome } from "../base/home.ts";
import { orchestratorHome } from "./orchestrator-session.ts";
import { factoryGit, git } from "../base/base-test-kit.ts";
import { runWave } from "./wave-runner.ts";
import { waveCommitsRef } from "./wave-review.ts";
import { writeTask } from "../task/tasks.ts";
import { approveBranch, BRANCH, caseDir, commit, forgetLanding, getWave, waveHeldSlots, setState, TAG, taskRecord, useWaveFixture, WAVE, waveRepo } from "./wave-test-kit.ts";

const test = useWaveFixture();

function gitOk(cwd: string, ...args: string[]): boolean {
  try {
    git(cwd, ...args);
    return true;
  } catch {
    return false;
  }
}

const REF = () => waveCommitsRef({ id: WAVE(), tag: TAG });
const kinds = async () => (await readWave(WAVE())).events.map((event) => ("stage" in event ? event.stage : event.kind));
const branchExists = (repo: string) => gitOk(repo, "rev-parse", "--verify", "--quiet", `refs/heads/${BRANCH}`);

/** What a landed wave of `subjects` on `from` must look like: one commit on `from`, which only the factory's git shows as the merge of the ref, its record, no branch, one merge event. */
async function expectLanded(repo: string, from: string, subjects: string[], landing: { files?: number; config?: boolean } = {}): Promise<void> {
  const wave = await getWave();
  expect(wave.stage).toBe("merged");
  const main = git(repo, "rev-parse", "main");
  expect(git(repo, "show", "-s", "--format=%P", "main")).toBe(from);
  expect(factoryGit(repo, "show", "-s", "--format=%P", "main")).toBe(`${from} ${git(repo, "rev-parse", REF())}`);
  expect(git(repo, "log", "--reverse", "--no-merges", "--format=%s", `${from}..${REF()}`)).toBe(subjects.join("\n"));
  expect(git(repo, "rev-parse", "main^{tree}")).toBe(git(repo, "rev-parse", `${REF()}^{tree}`));
  expect(branchExists(repo)).toBe(false);
  expect(await waveHeldSlots()).toEqual([]);
  expect(wave.merge).toEqual({ at: expect.any(String), from, to: main, ref: REF(), commits: subjects.length, subjects, ...landing });
  expect((await kinds()).filter((kind) => kind === "merge")).toHaveLength(1);
  const { tasks } = (await readWave(WAVE())).fold;
  const originals = git(repo, "rev-list", "--reverse", "--no-merges", `${from}..${REF()}`).split("\n");
  expect(await readLandedCommit(repo, main)).toEqual({
    commit: main,
    at: expect.any(String),
    repo,
    target: "main",
    kind: "wave",
    plan: null,
    waves: [WAVE()],
    goals: [],
    orchestrator: null,
    coders: tasks.map((task) => ({ task: task.id, session: task.sessionId! })),
    originals,
  });
}

/** Sends the approved wave straight to its merge, whose target may have moved since: no reviewer runs. */
async function startMerging(repo: string): Promise<void> {
  await approveBranch(repo);
  for (const stage of ["reviewing", "merging"] as const) await appendWaveEvent(WAVE(), { kind: "stage", stage, reason: null });
}

describe("a wave without a plan lands as one commit", () => {
  const reruns: [name: string, isBranchLeft: boolean][] = [
    ["a rerun after the move, the branch still there: no second commit, the branch deleted, one merge event", true],
    ["a rerun after the branch was deleted: the landing is recognised from git, one merge event", false],
  ];
  for (const [name, isBranchLeft] of reruns) {
    test(name, async () => {
      const repo = await waveRepo();
      const init = git(repo, "rev-parse", "main");
      await approveBranch(repo);
      expect(await runWave(WAVE())).toBe(0);
      const landed = git(repo, "rev-parse", "main");
      forgetLanding();
      if (isBranchLeft) git(repo, "branch", BRANCH, REF());
      expect(await runWave(WAVE())).toBe(0);
      expect(git(repo, "rev-parse", "main")).toBe(landed);
      await expectLanded(repo, init, ["feat: add b", "feat: add c"]);
    });
  }

  test("the record of a wave that had an orchestrator names its session", async () => {
    const repo = await waveRepo();
    await appendWaveEvent(WAVE(), { kind: "orchestrator_launch", agent: { tier: "big", model: "x/o", thinking: null } });
    await approveBranch(repo);

    expect(await runWave(WAVE())).toBe(0);

    expect(await readLandedCommit(repo, git(repo, "rev-parse", "main"))).toMatchObject({ orchestrator: orchestratorHome(WAVE()).sessionId });
  });

  test("a wave whose record cannot be written stays merged and tells the supervisor", async () => {
    const repo = await waveRepo();
    mkdirSync(join(factoryHome(), "landed-commits.jsonl"), { recursive: true });
    await approveBranch(repo);

    expect(await runWave(WAVE())).toBe(0);

    expect((await getWave()).stage).toBe("merged");
    const notes = (await readWave(WAVE())).events.filter((event) => event.kind === "note");
    expect(notes).toContainEqual(expect.objectContaining({ text: expect.stringContaining("is not recorded") }));
  });

  test("the target moved between the merge gates and the move: merged in again, then one entry on the new tip", async () => {
    // The gate commits to main on its first three runs: the review's and the merge's first two.
    const count = join(caseDir, "gate-runs");
    const repoPath = join(caseDir, "repo");
    const gate = `echo run >> ${count}; n=$(wc -l < ${count}); if [ $n -le 3 ]; then echo $n > ${repoPath}/m$n.txt && git -C ${repoPath} add m$n.txt && git -C ${repoPath} commit --quiet -m "main: m$n"; fi`;
    const repo = await waveRepo(`gates:\n  - ["true"]\nmerge_gates:\n  - ["sh", "-c", ${JSON.stringify(gate)}]\n`);
    await approveBranch(repo);
    expect(await runWave(WAVE())).toBe(0);
    const runs = readFileSync(count, "utf8").split("\n").filter(Boolean).length;
    // The review's run, then the merge's three: two found the target moved after them.
    expect(runs).toBe(4);
    expect((await getWave()).gates.map((gate) => [gate.phase, gate.passed])).toEqual([["review", true], ["merge", true]]);
    expect(git(repo, "log", "--format=%s", "main")).toBe("feat: Wave one\nmain: m3\nmain: m2\nmain: m1\ninit");
    await expectLanded(repo, git(repo, "rev-parse", "main^"), ["feat: add b", "feat: add c"], { files: 2, config: false });
  }, 30_000);

  test("a conflict task resolved the merge: one commit with the wave's title, its ref keeps every task commit", async () => {
    const repo = await waveRepo();
    const head = git(repo, "rev-parse", BRANCH);
    const onto = commit(repo, "b.txt", "main's b\n", "main: add b");
    // What the conflict task leaves: one commit on the branch that names the target's as merged.
    const work = join(caseDir, "resolve");
    git(repo, "worktree", "add", "--quiet", "--detach", work, head);
    expect(gitOk(work, "merge", "--quiet", onto)).toBe(false);
    const resolved = commit(work, "b.txt", "b\n", "fix: resolve the conflict");
    git(repo, "worktree", "remove", work);
    git(repo, "update-ref", `refs/heads/${BRANCH}`, resolved);
    await appendWaveEvent(WAVE(), { kind: "conflict", phase: "merge", key: "conflict-1", head, onto, files: ["b.txt"], from: { kind: "target" } });
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "conflict-1", title: "fix: resolve", request: "resolve", after: [], id: crypto.randomUUID() }] });
    const record = taskRecord(repo, "conflict-1", 3);
    await writeTask(record);
    setState("conflict-1", "done");
    await appendWaveEvent(WAVE(), { kind: "task", key: "conflict-1", taskId: record.id, sessionId: record.sessionId });
    await approveBranch(repo);

    expect(await runWave(WAVE())).toBe(0);

    expect(git(repo, "show", "-s", "--format=%B", "main")).toBe("feat: Wave one\n\n- feat: Task a\n- feat: Task b");
    expect(git(repo, "show", "-s", "--format=%P", "main")).toBe(onto);
    expect(git(repo, "rev-parse", REF())).toBe(resolved);
    expect((await getWave()).merge?.subjects).toEqual(["feat: add b", "feat: add c"]);
  });

  test("a branch that holds the wave's commits and changed their files merges the target afterwards without a conflict", async () => {
    const repo = await waveRepo();
    const downstream = join(caseDir, "downstream");
    git(repo, "worktree", "add", "--quiet", "-b", "downstream", downstream, BRANCH);
    commit(downstream, "b.txt", "downstream's b\n", "feat: build on b");
    commit(repo, "d.txt", "d\n", "main: add d");
    await startMerging(repo);
    expect(await runWave(WAVE())).toBe(0);

    factoryGit(downstream, "merge", "--quiet", "--no-edit", "main");

    expect(git(downstream, "show", "HEAD:b.txt")).toBe("downstream's b");
    expect(git(downstream, "diff", "--name-only", "main", "HEAD")).toBe("b.txt");
    expect(factoryGit(downstream, "merge-base", "--is-ancestor", REF(), "HEAD")).toBe("");
  });

  test("a wave whose tree the target holds already, as after a copy by hand, still lands as a commit", async () => {
    const repo = await waveRepo();
    commit(repo, "b.txt", "b\n", "main: add b");
    const target = commit(repo, "c.txt", "c\n", "feat: Wave one");
    await startMerging(repo);

    expect(await runWave(WAVE())).toBe(0);

    await expectLanded(repo, target, ["feat: add b", "feat: add c"], { files: 0, config: false });
  });

  test("a wave without commits of its own lands on the target's tip alone, and a rerun after the move finds that landing", async () => {
    const repo = await waveRepo();
    const target = git(repo, "rev-parse", "main");
    git(repo, "update-ref", `refs/heads/${BRANCH}`, target);
    expect(await runWave(WAVE())).toBe(0);
    const landed = git(repo, "rev-parse", "main");
    expect(git(repo, "show", "-s", "--format=%P", landed)).toBe(target);
    forgetLanding();

    expect(await runWave(WAVE())).toBe(0);

    expect(git(repo, "rev-parse", "main")).toBe(landed);
    expect((await getWave()).merge).toMatchObject({ from: target, to: landed, ref: REF(), subjects: [] });
    expect(await readLandedCommit(repo, landed)).toMatchObject({ kind: "wave", originals: [] });
  });
});
