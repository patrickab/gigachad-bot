/** Waves that land, end to end (`scenario-kit.ts`): real git, runners and `pi`; the model scripted. Outcome only. */
import { expect } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { events, scenario, verdict, write, writesNamed } from "./scenario-kit.ts";
import { readWave } from "../wave/wave-store.ts";
import { readRunFacts } from "../base/run-facts.ts";

scenario(
  "S4 a wave of two chained tasks lands as one commit on the target, a parallel wave lands on top",
  writesNamed,
  async (c) => {
    await c.act("repos.add");
    const { wave: a } = await c.act("waves.start", {
      tag: "s4/a",
      title: "feat: wave a",
      request: "review",
      tasks: [
        { key: "x", title: "feat: add b", request: "WRITE b.txt" },
        { key: "y", title: "feat: add c", request: "WRITE c.txt", after: ["x"] },
      ],
    });
    const { wave: b } = await c.act("waves.start", { tag: "s4/b", title: "feat: wave b", request: "review", tasks: [{ key: "z", title: "feat: add d", request: "WRITE d.txt" }] });
    const waited = await c.wait({ tag: "s4" });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    const [doneA, doneB] = [(await c.act("waves.get", { id: a.id })).wave, (await c.act("waves.get", { id: b.id })).wave];
    expect([doneA.stage, doneB.stage]).toEqual(["merged", "merged"]);
    // Each lands as one first-parent entry on the target, a merge commit of its last commit, kept under its ref.
    // When B landed first, A's ref also holds the merge that brought B in.
    expect(c.git("rev-list", "--first-parent", "--count", `${doneA.merge.from}..${doneA.merge.to}`)).toBe("1");
    expect(c.git("rev-list", "--no-merges", "--count", `${doneA.merge.from}..${doneA.merge.ref}`)).toBe("2");
    for (const file of ["b.txt", "c.txt", "d.txt"]) expect(c.git("show", `main:${file}`)).toBe(file);
    expect(c.git("rev-list", "--first-parent", "--merges", "--count", "main")).toBe("2");
    // Exactly the two merges: no `interrupted` for a task or wave whose runner ended after its last state.
    await c.until(() => events(c.notices).length >= 2);
    expect(events(c.notices).sort()).toEqual([`wave:${a.id}:merged`, `wave:${b.id}:merged`].sort());
    expect(doneA.usage.cost).toBeGreaterThan(0);
    // A merged wave's task commits landed as one commit: its removal needs no force.
    expect(await c.act("waves.remove", { id: a.id })).toEqual({ removed: a.id });
  },
);

scenario(
  "S20 a landed wave's run facts: its declaration, its agents' launches with the release, gates, merge, review wait and landing",
  writesNamed,
  async (c) => {
    await c.act("repos.add");
    const { wave } = await c.act("waves.start", { tag: "s20", title: "feat: wave", request: "review", tasks: [{ key: "x", title: "feat: add b", request: "WRITE b.txt", review: true }] });
    const waited = await c.wait({ wave: wave.id });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    const facts = await readRunFacts({ wave: wave.id });
    expect(facts.coveredWaves).toEqual([wave.id]);
    expect(new Set(facts.launches.map((launch) => launch.role))).toEqual(new Set(["coder", "reviewer"]));
    expect(facts.launches.filter((launch) => launch.release === null)).toEqual([]);
    expect(new Set(facts.gates.map((gate) => gate.kind))).toEqual(new Set(["task", "landing"]));
    expect(facts.merges.map((merge) => merge.task)).toEqual(["x"]);
    const spanKinds = new Set(facts.spans.map((span) => span.kind));
    for (const kind of ["agent", "review_wait", "landing"] as const) expect(spanKinds).toContain(kind);
  },
  { factory: 'gates:\n  - [sh, -c, "true"]\n' },
);

const secondStarted = Promise.withResolvers<void>();
const fixReachedSecond = Promise.withResolvers<void>();
let firstWaveReviews = 0;

scenario(
  "S4c a wave starts on the built code of the one before it, gets its review fix while both are open, and both merge without a conflict",
  async ({ role, prompt, request }) => {
    if (role === "coder") return prompt.includes("FIX b") ? [write("b.txt", "fixed\n")] : writesNamed({ role, prompt, request });
    if (!prompt.includes('Review the wave "feat: first"')) return verdict();
    if (++firstWaveReviews === 1) {
      await secondStarted.promise;
      return verdict({ file: "b.txt", severity: "major", claim: "FIX b" });
    }
    await fixReachedSecond.promise;
    return verdict();
  },
  async (c) => {
    await c.act("repos.add");
    const { wave: first } = await c.act("waves.start", {
      tag: "s4c/first",
      title: "feat: first",
      request: "review",
      tasks: [{ key: "x", title: "feat: add b", request: "WRITE b.txt" }, { key: "y", title: "feat: add c", request: "WRITE c.txt" }],
    });
    const { wave: second } = await c.act("waves.start", { tag: "s4c/second", title: "feat: second", request: "review", after: [first.id], tasks: [{ key: "z", title: "feat: add d", request: "WRITE d.txt" }] });
    await c.until(async () => (await readWave(second.id)).fold.tasks[0]!.started);
    expect((await readWave(first.id)).fold.merge).toBeNull();
    expect(c.git("show", `${second.branch}:b.txt`)).toBe("b.txt");
    secondStarted.resolve();
    await c.until(() => c.git("show", `${second.branch}:b.txt`) === "fixed");
    expect((await readWave(first.id)).fold.merge).toBeNull();
    fixReachedSecond.resolve();

    const waited = await c.wait({ tag: "s4c" });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    const folds = [(await readWave(first.id)).fold, (await readWave(second.id)).fold];
    expect(folds.map(({ stage, conflicts }) => [stage, conflicts])).toEqual([["merged", []], ["merged", []]]);
    expect(c.git("log", "--first-parent", "--format=%s", "main")).toBe("feat: second\nfeat: first\ninit");
    expect(["b.txt", "c.txt", "d.txt"].map((file) => c.git("show", `main:${file}`))).toEqual(["fixed", "c.txt", "d.txt"]);
  },
);

/** Holds every task's merge until `$HOME/release` exists. */
const TASK_GATE_WAITS_FOR_RELEASE = `task_gates:\n  - [sh, -c, 'while [ ! -f "$HOME/release" ]; do sleep 0.1; done']\n`;

/** The diffs y's reviewer read (`read_diff`). */
const yDiffs: string[] = [];

scenario(
  "S4b a task after another starts on its reviewed change and lands after it",
  ({ role, prompt }) => {
    if (role === "reviewer") return /^Review task y/m.test(prompt) ? [{ name: "read_diff", args: {} }] : verdict();
    if (prompt.includes("EDIT b.txt")) return [write("b.txt", "edited by y\n")];
    return writesNamed({ role, prompt, request: "" });
  },
  async (c) => {
    await c.act("repos.add");
    const { wave } = await c.act("waves.start", {
      tag: "s4b",
      title: "feat: wave",
      request: "review",
      tasks: [
        { key: "x", title: "feat: add b", request: "WRITE b.txt" },
        { key: "y", title: "feat: edit b", request: "EDIT b.txt", after: ["x"], review: true },
      ],
    });
    const taskOf = async (key: string) => (await c.act("waves.get", { id: wave.id })).wave.tasks.find((task: { key: string }) => task.key === key);
    await c.until(async () => (await readWave(wave.id)).fold.tasks.some((task) => task.key === "y" && task.started));
    expect((await taskOf("x")).state).not.toBe("done");
    writeFileSync(join(c.dir, "release"), "");
    const waited = await c.wait({ wave: wave.id });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    const merged = (await c.act("waves.get", { id: wave.id })).wave;
    expect(merged.stage).toBe("merged");
    // One first-parent entry on the target, the task commits kept under the wave's ref.
    expect(c.git("log", "--first-parent", "--format=%s", "main")).toBe("feat: wave\ninit");
    expect(c.git("log", "--reverse", "--format=%s", `${merged.merge.from}..${merged.merge.ref}`)).toBe("feat: add b\nfeat: edit b");
    expect(c.git("rev-parse", "main^{tree}")).toBe(c.git("rev-parse", `${merged.merge.ref}^{tree}`));
    expect(c.git("show", "main:b.txt")).toBe("edited by y");
    const { fold } = await readWave(wave.id);
    const yId = fold.tasks.find((task) => task.key === "y")?.id;
    const yReview = fold.taskReviews.find((review) => review.taskId === yId);
    expect(c.git("rev-list", merged.merge.ref).split("\n")).not.toContain(yReview?.base);
    expect(yDiffs).toHaveLength(1);
    expect(yDiffs[0]).toContain("+edited by y");
    expect(yDiffs[0]).toContain("-b.txt");
    expect(yDiffs[0]).not.toContain("new file mode");
  },
  {
    factory: TASK_GATE_WAITS_FOR_RELEASE,
    afterTool: ({ role, prompt }) => {
      if (role !== "reviewer") return undefined;
      yDiffs.push(prompt);
      return verdict();
    },
  },
);
