/** A task end to end (`scenario-kit.ts`): real git, runners and `pi`, a thread coder; the model scripted. Outcome only. */
import { expect } from "bun:test";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { CODER_DONE } from "agent-definitions/contracts";
import { callAction } from "../core.ts";
import { askSupervisor, bash, events, isPoolMessage, scenario, write, writesNamed, type Script } from "./scenario-kit.ts";

scenario(
  "S1 a task: the coder writes, the target fast-forwards to one commit",
  () => [write("b.txt", "b\n")],
  async (c) => {
    const before = c.git("rev-parse", "main");
    const task = await c.act("tasks.start", { title: "feat: add b", request: "add b.txt" });
    const waited = await c.wait({ ids: [task.id] });
    expect(waited.timedOut).toBe(false);
    const done = await c.act("tasks.get", { id: task.id });
    expect(done.state).toBe("done");
    expect(c.git("rev-parse", "main~1")).toBe(before);
    expect(c.git("show", "main:b.txt")).toBe("b");
    expect(c.calls.map((call) => call.role)).toEqual(["coder"]);
    expect(done.usage.cost).toBeGreaterThan(0);
  },
);

const GATE_NEEDS_C = 'gates:\n  - [sh, -c, "test -f c.txt || { echo NEED-C; exit 1; }"]\n';

scenario(
  "S2 a red merge gate goes back to the coder; out of rounds the task blocks, the target unmoved; a retry gets a fresh budget and lands only the green change",
  (() => {
    let n = 0;
    return ({ role }) => (role === "coder" ? [write(++n < 3 ? "b.txt" : "c.txt", `${n}\n`)] : undefined);
  })(),
  async (c) => {
    const before = c.git("rev-parse", "main");
    const task = await c.act("tasks.start", { title: "feat: add c", request: "add c.txt", overrides: { maxRounds: 2 } });
    await c.wait({ ids: [task.id] });
    const blocked = await c.act("tasks.get", { id: task.id });
    expect([blocked.state, blocked.reason]).toEqual(["blocked", "max_rounds: gates"]);
    expect(c.git("rev-parse", "main")).toBe(before);
    expect(c.calls[1].prompt).toContain("NEED-C");
    await c.until(() => c.notices.length > 0);
    expect(events(c.notices)).toEqual([`task:${task.id}:blocked`]);
    await c.act("tasks.retry", { id: task.id });
    await c.wait({ ids: [task.id] });
    const done = await c.act("tasks.get", { id: task.id });
    expect([done.state, done.round]).toEqual(["done", 3]);
    expect(c.git("rev-parse", "main~1")).toBe(before);
    expect(c.git("show", "main:c.txt")).toBe("3");
  },
  { factory: GATE_NEEDS_C },
);

scenario(
  "S7 a coder's question: waiting_answer, the message and one notice to the origin, the owner's answer continues the same round",
  ({ prompt }) => (prompt.includes("ANSWER-B") ? [write("b.txt", "b\n")] : [askSupervisor("which file?")]),
  async (c) => {
    const task = await c.act("tasks.start", { title: "feat: add b", request: "add a file" });
    const waited = await c.wait({ ids: [task.id] });
    expect(waited.attention).toEqual([task.id]);
    const asking = await c.act("tasks.get", { id: task.id });
    expect([asking.state, asking.question]).toEqual(["waiting_answer", "which file?"]);
    // Both before the answer: a look after it no longer tells of the question.
    await c.until(() => c.notices.some(isPoolMessage) && c.notices.some((notice) => !isPoolMessage(notice)));
    // Without a calling session it is the owner who speaks.
    await callAction("tasks.message", { id: task.id, text: "ANSWER-B" }, { cwd: c.repo });
    await c.wait({ ids: [task.id] });
    const done = await c.act("tasks.get", { id: task.id });
    expect([done.state, done.round]).toEqual(["done", 1]);
    const [messages, notices] = [c.notices.filter(isPoolMessage), c.notices.filter((notice) => !isPoolMessage(notice))];
    expect(messages.map(({ text }) => text.includes("which file?"))).toEqual([true]);
    expect(events(notices)).toEqual([`task:${task.id}:waiting_answer`]);
    const answers = c.calls.filter(({ prompt }) => prompt.includes("ANSWER-B"));
    expect(answers.map(({ prompt }) => prompt.startsWith("The owner wrote this message:"))).toEqual([true]);
  },
);

scenario(
  "S8 a message to a done task outside a wave: a new run on the target's tip merges again under the coder's title, each commit holds its coder's bullets, the view sums both runs",
  ({ prompt }) => {
    const handOver = (message: object) => ({ name: CODER_DONE.name, args: { done: "written", open_points: [], ...message } });
    if (prompt.includes("FOLLOW-C")) return [write("c.txt", "x\n"), handOver({ title: "feat: add c", changes: ["c.txt is new", "b.txt stays"] })];
    return [write("b.txt", "x\n"), handOver({ changes: ["b.txt is new"] })];
  },
  async (c) => {
    const task = await c.act("tasks.start", { title: "feat: add b", request: "add b.txt" });
    await c.wait({ ids: [task.id] });
    const first = await c.act("tasks.get", { id: task.id });
    expect([first.state, first.actions.includes("tasks.message")]).toEqual(["done", true]);
    // The target moves on: the follow-up starts from the target's tip.
    writeFileSync(join(c.repo, "d.txt"), "d\n");
    c.git("add", "d.txt");
    c.git("commit", "--quiet", "-m", "chore: add d");
    await c.act("tasks.message", { id: task.id, text: "FOLLOW-C" });
    await c.wait({ ids: [task.id] });
    const done = await c.act("tasks.get", { id: task.id });
    expect([done.state, done.round]).toEqual(["done", 2]);
    expect(c.git("log", "--format=%s", "main")).toBe("feat: add c\nchore: add d\nfeat: add b\ninit");
    expect(c.git("log", "-1", "--format=%B", "main")).toBe("feat: add c\n\n- c.txt is new\n- b.txt stays");
    expect(c.git("log", "-1", "--format=%B", "main~2")).toBe("feat: add b\n\n- b.txt is new");
    expect(done.usage.cost).toBeGreaterThan(first.usage.cost);
  },
);

/** Holds the gates until it exists: a task whose coder still works when the other lands would sync with the moved target and prove it. */
const BOTH_MERGE = "both-merge";

/** A gate that notes the text files of the tree it runs on, one line per run, once `BOTH_MERGE` exists. */
const GATE_NOTES_TREE = `gates:\n  - [sh, -c, 'until [ -e "$HOME/${BOTH_MERGE}" ]; do sleep 0.1; done; echo *.txt >> "$HOME/gated"']\n`;

scenario(
  "S16 two fast-lane tasks finishing together merge one after the other, the second gated on the first's tree",
  writesNamed,
  async (c) => {
    const before = c.git("rev-parse", "main");
    const tasks = await Promise.all(["b.txt", "c.txt"].map((path) => c.act("tasks.start", { title: `feat: add ${path}`, request: `WRITE ${path}` })));
    await c.until(async () => {
      const views = await Promise.all(tasks.map(({ id }) => c.act("tasks.get", { id })));
      return views.every(({ state }) => state === "merging");
    });
    writeFileSync(join(c.dir, BOTH_MERGE), "");
    const waited = await c.wait({ ids: tasks.map((task) => task.id) });
    expect([waited.timedOut, waited.attention]).toEqual([false, []]);
    expect(c.git("rev-parse", "main~2")).toBe(before);
    const gatedTrees = readFileSync(join(c.dir, "gated"), "utf8").trim().split("\n");
    expect([gatedTrees.length, gatedTrees.at(-1)]).toEqual([2, "a.txt b.txt c.txt"]);
  },
  { factory: GATE_NOTES_TREE },
);

/** Changes `a.txt` on the target; the coder's first model call runs it, after the sync its run started with. */
const changeTargetA = Promise.withResolvers<() => void>();

scenario(
  "S18 a fast-lane task conflicting with the target is told at its turn's end, and its resolution merges",
  (() => {
    let calls = 0;
    return async () => {
      if (++calls > 1) return [bash("grep -q '^<<<<<<<' a.txt && printf 'resolved\\n' > a.txt")];
      (await changeTargetA.promise)();
      return [write("a.txt", "x\n")];
    };
  })(),
  async (c) => {
    changeTargetA.resolve(() => {
      writeFileSync(join(c.repo, "a.txt"), "main\n");
      c.git("commit", "--quiet", "-am", "main's a");
    });
    const task = await c.act("tasks.start", { title: "feat: a is x", request: "change a.txt" });
    await c.wait({ ids: [task.id] });
    const done = await c.act("tasks.get", { id: task.id });
    expect([done.state, done.round]).toEqual(["done", 1]);
    expect(c.git("show", "main:a.txt")).toBe("resolved");
    expect(c.git("show", "main~1:a.txt")).toBe("main");
  },
);

/** A coder writes `b.txt` with the text its request names (`B=<text>`). */
const writesB: Script = ({ prompt }) => {
  const text = prompt.match(/B=(\S+)/)?.[1];
  return text === undefined ? undefined : [write("b.txt", `${text}\n`)];
};

scenario(
  "S19 a landing renders the module map into its own commit; a landing that leaves the map unchanged changes no page",
  writesB,
  async (c) => {
    const before = c.git("rev-parse", "main");
    const first = await c.act("tasks.start", { title: "feat: add b", request: "B=first" });
    await c.wait({ ids: [first.id] });
    expect((await c.act("tasks.get", { id: first.id })).state).toBe("done");
    expect([c.git("rev-parse", "main~1"), c.git("log", "-1", "--format=%s", "main"), c.git("show", "main:b.txt")]).toEqual([before, "feat: add b", "first"]);
    const landedPaths = c.git("diff-tree", "--no-commit-id", "--name-only", "-r", "main").split("\n");
    expect(landedPaths).toContain(".docs/module-map.md");
    expect(landedPaths.filter((path) => path !== ".docs/module-map.md" && !path.startsWith(".docs/map/"))).toEqual(["b.txt"]);

    // Another content of b.txt, no note and no header comment: the map stays as rendered.
    const rendered = c.git("rev-parse", "main");
    const second = await c.act("tasks.start", { title: "feat: change b", request: "B=second" });
    await c.wait({ ids: [second.id] });
    expect((await c.act("tasks.get", { id: second.id })).state).toBe("done");
    expect([c.git("rev-parse", "main~1"), c.git("show", "main:b.txt")]).toEqual([rendered, "second"]);
    expect(c.git("diff-tree", "--no-commit-id", "--name-only", "-r", "main")).toBe("b.txt");
  },
  { renderMap: true },
);
