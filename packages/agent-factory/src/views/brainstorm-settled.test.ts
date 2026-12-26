import { expect, test } from "bun:test";
import type { BrainstormAnswer } from "../answers.ts";
import { splitSettled } from "./brainstorm-settled.ts";

const workNode = (kind: string, id: string, parent: string | null, state: string) => ({ kind, id, parent, state, title: id, why: null, progress: null, after: [], actions: [] });
const graphNode = (kind: string, id: string, from: string[]) => ({ kind, id, from, title: id });

/** An ended and a running plan, each with a wave, a task, an agent of the task, one of the plan and a point. */
function answer(endedPointText = "t"): BrainstormAnswer {
  const sides = [{ name: "old", state: "done" }, { name: "new", state: "running" }];
  const point = (name: string) => ({ id: `point-${name}`, from: [`plan-${name}`], text: name === "old" ? endedPointText : "t" });
  // SAFETY: the fields the split reads.
  return {
    version: 1, repo: "/r", store: "r/brainstorm",
    logs: { plan: { seq: 1, items: sides.map(({ name }) => ({ id: `plan-${name}` })) }, point: { seq: 7, items: sides.map(({ name }) => point(name)) } },
    graph: {
      roots: [],
      nodes: sides.flatMap(({ name }) => [
        graphNode("plan", `plan-${name}`, []), graphNode("point", `point-${name}`, [`plan-${name}`]), graphNode("wave", `wave-${name}`, [`plan-${name}`]),
        graphNode("task", `task-${name}`, [`wave-${name}`]), graphNode("agent", `coder-${name}`, [`task-${name}`]), graphNode("agent", `architect-${name}`, [`plan-${name}`]),
      ]),
    },
    work: { nodes: sides.flatMap(({ name, state }) => [workNode("task", `task-${name}`, `wave-${name}`, state), workNode("wave", `wave-${name}`, `plan-${name}`, state), workNode("plan", `plan-${name}`, null, state)]) },
  } as unknown as BrainstormAnswer;
}
const ids = (items: readonly { id: string }[]) => items.map(({ id }) => id).sort();

test("what hangs under an ended plan is split off, its record and everything of a running plan stay", () => {
  const split = splitSettled(answer(), "");
  expect(ids(split.settled.part!.graphNodes)).toEqual(["architect-old", "coder-old", "point-old", "task-old", "wave-old"]);
  expect(ids(split.settled.part!.workNodes)).toEqual(["task-old", "wave-old"]);
  expect(ids(split.settled.part!.points)).toEqual(["point-old"]);
  expect(ids(split.graph.nodes)).toEqual(["architect-new", "coder-new", "plan-new", "plan-old", "point-new", "task-new", "wave-new"]);
  expect(ids(split.work.nodes)).toEqual(["plan-new", "plan-old", "task-new", "wave-new"]);
  expect(split.logs.point).toMatchObject({ seq: 7, items: [{ id: "point-new" }] });
});

test("a caller that holds the settled part is not sent it again until something in it changed", () => {
  const { key } = splitSettled(answer(), "").settled;
  expect(splitSettled(answer(), key).settled).toEqual({ key, part: null });
  const changed = splitSettled(answer("edited"), key).settled;
  expect(changed.key).not.toBe(key);
  expect(changed.part).not.toBeNull();
});
