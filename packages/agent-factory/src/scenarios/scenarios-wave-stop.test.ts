/** Waves that stop, are told or block on gates, end to end (`scenario-kit.ts`): real git, runners and `pi`; the model scripted. Outcome only. */
import { expect } from "bun:test";
import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { askSupervisor, events, isPoolMessage, scenario, terminate, verdict, write, writesNamed, type Case } from "./scenario-kit.ts";
import { lockHeld } from "../base/lock.ts";
import { proofsDir } from "../central-worktree/central.ts";
import { liveWaveRunners, readWave, wavePokePath } from "../wave/wave-store.ts";

{
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  scenario(
    "S8 contracts.apply during a wave: the running task told once, the waiting one with its answer, the pending one at its start, the done one listed",
    async (call) => {
      if (call.role === "coder" && call.prompt.includes("WRITE r.txt")) await held;
      if (call.role === "coder" && call.prompt.includes("WRITE w.txt")) return [askSupervisor("w?")];
      if (call.role === "coder" && call.prompt.includes("ANSWER-W")) return [write("w.txt", "w\n")];
      return writesNamed(call);
    },
    async (c) => {
      await c.act("repos.add");
      const { wave } = await c.act("waves.start", {
        tag: "s8",
        title: "feat: wave",
        request: "review",
        plan: "plan",
        contracts: ["api"],
        tasks: ["d", "r", "w"].map((key) => ({ key, title: `feat: add ${key}`, request: `WRITE ${key}.txt` })).concat({ key: "p", title: "feat: add p", request: "WRITE p.txt", after: ["w"] } as never),
      });
      const state = async (key: string) => (await c.act("waves.get", { id: wave.id })).wave.tasks.find((task: { key: string }) => task.key === key);
      await c.until(async () => (await state("d")).state === "done" && (await state("w")).state === "waiting_answer" && (await state("r")).state === "running");
      const asking = (await state("w")).taskId;
      await c.until(() => events(c.notices).includes(`task:${asking}:waiting_answer`));
      const applied = await c.act("contracts.apply", { plan: "plan", name: "api", op: { op: "update", path: "answer", id: "f0", text: "FACT-2" } });
      const keys = (tasks: { key: string }[]) => tasks.map((task) => task.key);
      expect([keys(applied.notified), keys(applied.kept), keys(applied.done)]).toEqual([["r"], ["w"], ["d"]]);
      release();
      await c.act("tasks.message", { id: (await state("w")).taskId, text: "ANSWER-W" });
      await c.wait({ wave: wave.id });
      expect((await c.act("waves.get", { id: wave.id })).wave.stage).toBe("merged");
      const told = c.calls.filter((call) => call.role === "coder" && call.prompt.includes("FACT-2"));
      // The running one as a follow-up, the waiting one with its answer, in either order; the pending one reads the store at its start.
      expect(told.map((call) => call.prompt.includes("ANSWER-W")).sort()).toEqual([false, true]);
      expect(c.calls.some((call) => call.prompt.includes("WRITE p.txt") && call.prompt.includes("run/contract/api"))).toBe(true);
      await c.until(() => events(c.notices).includes(`wave:${wave.id}:merged`));
      expect(events(c.notices.filter((notice) => !isPoolMessage(notice))).sort()).toEqual([`task:${asking}:waiting_answer`, `wave:${wave.id}:contract`, `wave:${wave.id}:merged`].sort());
    },
    { store: { memories: { "run/contract/api/answer": ["{ok}"] }, docs: {} } },
  );
}

{
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  const results: string[] = [];
  /** The medium finding reaches no fix task: a later review can only have it from the earlier verdict. */
  const rejection = verdict({ file: "b.txt", severity: "high", claim: "WRITE e.txt" }, { file: "b.txt", severity: "medium", claim: "MINOR-OF-REVIEW-1" });
  scenario(
    "S9 a wave runner stopped mid-review: the notifier retries it once, which lands it; a later review gets the earlier verdict, never an earlier review's diff",
    (call) => {
      if (call.role === "reviewer") return [{ name: "read_diff", args: {} }];
      return call.prompt.includes("WRITE b.txt") ? [write("b.txt", "DIFF-SECRET\n")] : writesNamed(call);
    },
    async (c) => {
      await c.act("repos.add");
      const before = c.git("rev-parse", "main");
      const { wave } = await c.act("waves.start", { tag: "s9", title: "feat: wave", request: "review", tasks: [{ key: "x", title: "feat: add b", request: "WRITE b.txt" }] });
      // The first review rejects, the review of the fixed wave is held.
      await c.until(() => results.length > 1);
      await terminate(wave.id);
      // The notifier retries the interrupted wave itself, once.
      await c.until(() => events(c.notices).includes(`retry:${wave.id}`));
      release();
      await c.wait({ wave: wave.id });
      expect((await c.act("waves.get", { id: wave.id })).wave.stage).toBe("merged");
      expect([c.git("rev-parse", "main~1"), c.git("show", "main:b.txt")]).toEqual([before, "DIFF-SECRET"]);
      await c.until(() => events(c.notices).includes(`wave:${wave.id}:merged`));
      // The fix task's quiet line is left out: it is not told on every run.
      expect(events(c.notices).filter((event) => !event.endsWith(":fix"))).toEqual([`retry:${wave.id}`, `wave:${wave.id}:merged`]);
      // The rejected review, the one cut short and its retry: each of the later two starts afresh.
      const reviewStarts = c.calls.filter((call) => call.role === "reviewer").map((call) => call.request);
      expect(reviewStarts.map((request) => request.includes("MINOR-OF-REVIEW-1"))).toEqual([false, true, true]);
      for (const request of reviewStarts) expect(request).not.toContain("DIFF-SECRET");
    },
    {
      afterTool: async ({ role, prompt }) => {
        if (role !== "reviewer") return undefined;
        results.push(prompt);
        if (results.length === 1) return rejection;
        if (results.length > 2) return verdict();
        await held;
        return undefined;
      },
    },
  );
}

/** The suite fails while the tree holds `broken` (the target's fault) or `own` (the wave's). */
const SUITE_FAILS_ON_BREAKAGE = 'gates: []\nmerge_gates:\n  - [sh, -c, "test ! -e broken && test ! -e own"]\n';

const stageOf = async (c: Case, id: string): Promise<string> => (await c.act("waves.get", { id })).wave.stage;
const factoryRetries = async (id: string): Promise<number> => (await readWave(id)).events.filter((event) => event.kind === "note" && event.by === "retry").length;

/** Proves `main` and waits until the proof's runner and the wave runners it poked rested. */
async function proveMain(c: Case, pokedWave: string): Promise<void> {
  const { proof } = await c.act("gates.prove", { branch: "main" });
  const proofRunnerLock = join(proofsDir(), `${proof.id}.runner.lock`);
  await c.until(async () => {
    const isProofDone = !(await lockHeld(proofRunnerLock));
    return isProofDone && !existsSync(wavePokePath(pokedWave)) && (await liveWaveRunners(pokedWave)).length === 0;
  });
}

scenario(
  "S21 a wave blocked by its target's gates retries itself once the fixed target passes its proof; a wave broken by its own work is retried once per tip",
  writesNamed,
  async (c) => {
    await c.act("repos.add");
    writeFileSync(join(c.repo, "broken"), "x\n");
    c.git("add", "broken");
    c.git("commit", "--quiet", "-m", "break main");
    const { wave: inherited } = await c.act("waves.start", { tag: "s21a", title: "feat: b", request: "review", tasks: [{ key: "x", title: "feat: add b", request: "WRITE b.txt" }] });
    await c.until(async () => (await stageOf(c, inherited.id)) === "blocked");
    c.git("rm", "--quiet", "broken");
    c.git("commit", "--quiet", "-m", "fix main");
    await c.act("gates.prove", { branch: "main" });
    await c.until(async () => (await stageOf(c, inherited.id)) === "merged");
    expect(c.git("show", "main:b.txt")).toBe("b.txt");
    expect(await factoryRetries(inherited.id)).toBe(1);
    await c.until(() => events(c.notices).includes(`wave:${inherited.id}:note`));

    const { wave: own } = await c.act("waves.start", { tag: "s21b", title: "feat: own", request: "review", tasks: [{ key: "y", title: "feat: add own", request: "WRITE own" }] });
    await c.until(async () => (await stageOf(c, own.id)) === "blocked");
    // The first passing proof of the tip after the block: one retry, which blocks again on the wave's own file.
    await proveMain(c, own.id);
    expect([await stageOf(c, own.id), await factoryRetries(own.id)]).toEqual(["blocked", 1]);
    // The same tip proven again: no second retry.
    await proveMain(c, own.id);
    expect([await stageOf(c, own.id), await factoryRetries(own.id)]).toEqual(["blocked", 1]);
    expect(c.git("ls-tree", "--name-only", "main", "own")).toBe("");
  },
  { factory: SUITE_FAILS_ON_BREAKAGE },
);
