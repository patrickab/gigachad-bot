/**
 * A wave lands as one merge commit (`wave-review.ts` `merge`, `landing-commit.ts` `mergeLandingCommit`), over real git repos in a
 * temp dir: the wave's tasks are records whose sessions say `done`, their work commits on the wave's central branch,
 * whose final review is recorded as approved.
 */
import { describe, expect } from "bun:test";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { wavePath, appendWaveEvent, readWave, rebuildWaveState } from "./wave-store.ts";
import { git } from "../base/base-test-kit.ts";
import { runWave } from "./wave-runner.ts";
import { waveCommitsRef } from "./wave-review.ts";
import { writeTask } from "../task/tasks.ts";
import { approveBranch, BRANCH, caseDir, commit, getWave, waveHeldSlots, setState, TAG, taskRecord, useWaveFixture, WAVE, waveRepo } from "./wave-test-kit.ts";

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

/** Cuts the wave's log and kept state back to before its `merge` event: as if its runner died after the target moved. */
async function forgetLanding(): Promise<void> {
  const lines = readFileSync(wavePath(WAVE()), "utf8").split("\n").filter(Boolean);
  const at = lines.findIndex((line) => (JSON.parse(line) as { data?: { kind?: string } }).data?.kind === "merge");
  expect(at).toBeGreaterThan(0);
  writeFileSync(wavePath(WAVE()), `${lines.slice(0, at).join("\n")}\n`);
  await rebuildWaveState(WAVE());
}

/** What a landed wave of `subjects` on `from` must look like: a merge commit of `from` and the ref, no branch, one merge event. */
async function expectLanded(repo: string, from: string, subjects: string[], landing: { files?: number; config?: boolean } = {}): Promise<void> {
  const wave = await getWave();
  expect(wave.stage).toBe("merged");
  const main = git(repo, "rev-parse", "main");
  expect(git(repo, "show", "-s", "--format=%P", "main")).toBe(`${from} ${git(repo, "rev-parse", REF())}`);
  expect(git(repo, "log", "--reverse", "--no-merges", "--format=%s", `${from}..${REF()}`)).toBe(subjects.join("\n"));
  expect(git(repo, "rev-parse", "main^{tree}")).toBe(git(repo, "rev-parse", `${REF()}^{tree}`));
  expect(branchExists(repo)).toBe(false);
  expect(await waveHeldSlots()).toEqual([]);
  expect(wave.merge).toEqual({ at: expect.any(String), from, to: main, ref: REF(), commits: subjects.length, subjects, ...landing });
  expect((await kinds()).filter((kind) => kind === "merge")).toHaveLength(1);
}

/** Sends the approved wave straight to its merge, whose target may have moved since: no reviewer runs. */
async function startMerging(repo: string): Promise<void> {
  await approveBranch(repo);
  for (const stage of ["reviewing", "merging"] as const) await appendWaveEvent(WAVE(), { kind: "stage", stage, reason: null });
}

describe("a wave lands as one merge commit", () => {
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
      await forgetLanding();
      if (isBranchLeft) git(repo, "branch", BRANCH, REF());
      expect(await runWave(WAVE())).toBe(0);
      expect(git(repo, "rev-parse", "main")).toBe(landed);
      await expectLanded(repo, init, ["feat: add b", "feat: add c"]);
    });
  }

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
    expect(git(repo, "log", "--first-parent", "--format=%s", "main")).toBe("feat: Wave one\nmain: m3\nmain: m2\nmain: m1\ninit");
    await expectLanded(repo, git(repo, "rev-parse", "main^"), ["feat: add b", "feat: add c"], { files: 2, config: false });
  }, 30_000);

  test("a conflict task resolved the merge: one entry with the wave's title, its ref keeps every task commit", async () => {
    const repo = await waveRepo();
    const head = git(repo, "rev-parse", BRANCH);
    const onto = commit(repo, "b.txt", "main's b\n", "main: add b");
    // What the conflict task leaves: the branch on the target's tip with one commit of the whole resolved change.
    const work = join(caseDir, "resolve");
    git(repo, "worktree", "add", "--quiet", "--detach", work, onto);
    writeFileSync(join(work, "c.txt"), "c\n");
    const resolved = commit(work, "b.txt", "b\n", "fix: resolve the conflict");
    git(repo, "worktree", "remove", work);
    git(repo, "update-ref", `refs/heads/${BRANCH}`, resolved);
    await appendWaveEvent(WAVE(), { kind: "conflict", phase: "merge", key: "conflict-1", head, onto, files: ["b.txt"] });
    await appendWaveEvent(WAVE(), { kind: "tasks", tasks: [{ key: "conflict-1", title: "fix: resolve", request: "resolve", after: [], id: crypto.randomUUID() }] });
    const record = taskRecord(repo, "conflict-1", 3);
    await writeTask(record);
    setState("conflict-1", "done");
    await appendWaveEvent(WAVE(), { kind: "task", key: "conflict-1", taskId: record.id, sessionId: record.sessionId });
    await approveBranch(repo);

    expect(await runWave(WAVE())).toBe(0);

    expect(git(repo, "log", "-1", "--format=%s", "main")).toBe("feat: Wave one");
    expect(git(repo, "show", "-s", "--format=%P", "main")).toBe(`${onto} ${git(repo, "rev-parse", REF())}`);
    expect(git(repo, "show", "-s", "--format=%P", REF())).toBe(`${resolved} ${head}`);
    expect(git(repo, "log", "--no-merges", "--format=%s", `${onto}..${REF()}`).split("\n").sort()).toEqual(["feat: add b", "feat: add c", "fix: resolve the conflict"]);
    expect((await getWave()).merge?.subjects).toHaveLength(3);
  });

  test("a branch that holds the wave's commits and changed their files merges the target afterwards without a conflict", async () => {
    const repo = await waveRepo();
    const downstream = join(caseDir, "downstream");
    git(repo, "worktree", "add", "--quiet", "-b", "downstream", downstream, BRANCH);
    commit(downstream, "b.txt", "downstream's b\n", "feat: build on b");
    commit(repo, "d.txt", "d\n", "main: add d");
    await startMerging(repo);
    expect(await runWave(WAVE())).toBe(0);

    expect(gitOk(downstream, "merge", "--quiet", "--no-edit", "main")).toBe(true);

    expect(git(downstream, "show", "HEAD:b.txt")).toBe("downstream's b");
    expect(git(downstream, "diff", "--name-only", "main", "HEAD")).toBe("b.txt");
    expect(git(downstream, "merge-base", "--is-ancestor", REF(), "HEAD")).toBe("");
  });

  test("a wave on a stack commit of an earlier release lands with its own change only", async () => {
    const repo = await waveRepo();
    const work = join(caseDir, "stack");
    git(repo, "worktree", "add", "--quiet", "--detach", work, "main");
    const stack = commit(work, "pred.txt", "one\n", "factory: stack of 1 passed changes");
    git(repo, "worktree", "remove", work);
    git(repo, "rebase", "--quiet", "--onto", stack, "main", BRANCH);
    git(repo, "checkout", "--quiet", "main");
    await appendWaveEvent(WAVE(), { kind: "start", base: stack });
    // The upstream landed in another form than the stack commit holds.
    const upstream = commit(repo, "pred.txt", "one\ntwo\n", "feat: Predecessor");
    await startMerging(repo);

    expect(await runWave(WAVE())).toBe(0);

    const { stage, merge } = await getWave();
    expect([stage, merge?.from, merge?.subjects]).toEqual(["merged", upstream, ["feat: add b", "feat: add c"]]);
    expect((await kinds()).includes("conflict")).toBe(false);
    expect(git(repo, "diff", "--name-only", "main^", "main")).toBe("b.txt\nc.txt");
    expect(git(repo, "show", "main:pred.txt")).toBe("one\ntwo");
  });

  test("a wave whose tree the target holds already, as after the squash of an earlier release, still lands as a merge commit", async () => {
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
    await forgetLanding();

    expect(await runWave(WAVE())).toBe(0);

    expect(git(repo, "rev-parse", "main")).toBe(landed);
    expect((await getWave()).merge).toMatchObject({ from: target, to: landed, ref: REF(), subjects: [] });
  });
});
