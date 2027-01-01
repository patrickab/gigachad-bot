/** The agents' `factory` tool (`factory-tool.ts`): the actions each role is offered, and an orchestrator's calls on its own wave, over the fixture of `core-test-kit.ts`. */
import { afterEach, expect, mock, spyOn, test } from "bun:test";
import { ACTIONS, type ActionName } from "../core.ts";
import { AGENT_ROLES, type ToolRole } from "../agents/agent-roles.ts";
import { RUN } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture, writeRestingTask } from "../task/core-test-kit.ts";
import { sentCommands, stubTaskRunners } from "./actions-test-kit.ts";
import { readDecisions } from "../notify/decisions.ts";
import { agentError } from "../views/agent-view.ts";
import { PARAM_DESCRIPTIONS } from "./action.ts";
import { agentActions, callFactoryTool, hasView, offeredActions } from "./factory-tool.ts";
import { FactoryError } from "../base/util.ts";
import { pendingMessages } from "../agents/message-client.ts";
import { messageData, postAddress } from "../agents/messages.ts";
import { useInProcessPools } from "../wave/in-process-agents-test-kit.ts";
import { appendWaveEvent, createWave } from "../wave/wave-store.ts";
import { declaration, liveWaveRunner } from "../wave/wave-test-kit.ts";

useInProcessPools();
useCoreFixture();
afterEach(() => mock.restore());

test.each([
  ["coder", "tasks.start"],
  ["coder", "plans.report"],
  ["reviewer", "tasks.list"],
] as [ToolRole, string][])("callFactoryTool refuses %s calling %s", async (role, action) => {
  const call = callFactoryTool({ action }, role, {});
  await expect(call).rejects.toBeInstanceOf(FactoryError);
  await expect(call).rejects.toMatchObject({ code: "invalid" });
});

test("agentActions(\"supervisor\") all have a view and hold every action the factory calls as supervisor", () => {
  const offered = agentActions("supervisor");
  expect(offered.filter((name) => !hasView(name))).toEqual([]);
  expect(offered).toEqual(expect.arrayContaining(["waves.add", "tasks.update", "tasks.retry", "tasks.message", "plans.get", "plans.finish", "scouts.start"]));
});

test("offeredActions(\"supervisor\") leaves out the repair actions, which stay callable", async () => {
  const offered = offeredActions("supervisor");
  expect(offered.filter((name) => ACTIONS[name].repair === true)).toEqual([]);
  expect(offered).toEqual(expect.arrayContaining(["waves.list", "waves.get", "waves.start", "plans.get", "plans.report", "contracts.apply", "waves.table", "insights", "graph.get", "graph.goal", "graph.apply"]));
  expect(offered).not.toContain("plans.finish");
  expect(offered).not.toContain("workspaces.land");
  const call = callFactoryTool({ action: "plans.finish", plan: "/no/such/plan" }, "supervisor", {});
  await expect(call).rejects.toMatchObject({ code: "not_found" });
});

const OFFERED_BY_ROLE: Record<string, ActionName[]> = {
  coder: ["tasks.get", "tasks.diff", "waves.get"],
  documenter: ["tasks.get", "tasks.diff", "waves.get"],
  reviewer: [],
  scout: [],
  orchestrator: ["waves.add", "tasks.update", "tasks.retry", "tasks.cancel", "tasks.message", "tasks.get", "tasks.diff", "waves.get", "graph.get", "graph.goal", "graph.apply"],
  architect: ["tasks.get", "tasks.diff", "waves.get", "waves.list", "graph.get", "graph.goal", "graph.apply"],
};

test.each([...AGENT_ROLES])("offeredActions(%s) is the role's declared list", (role) => {
  expect(offeredActions(role)).toEqual(OFFERED_BY_ROLE[role]!);
});

test.each(["supervisor", ...AGENT_ROLES] as ToolRole[])("%s is not offered the actions for programs", (role) => {
  const programActions = ["figures.export", "reviews.findings", "reviews.texts"];
  expect(Object.keys(ACTIONS)).toEqual(expect.arrayContaining(programActions));
  expect(agentActions(role).filter((name) => programActions.includes(name))).toEqual([]);
});

test.each(["supervisor", ...AGENT_ROLES] as ToolRole[])("every param the actions of %s describe differently has a shared description", (role) => {
  const descriptionsByParam = new Map<string, Set<unknown>>();
  for (const name of offeredActions(role)) {
    for (const [param, { description }] of Object.entries(ACTIONS[name].params.properties)) {
      descriptionsByParam.set(param, (descriptionsByParam.get(param) ?? new Set()).add(description));
    }
  }
  const ambiguousParams = [...descriptionsByParam].filter(([, descriptions]) => descriptions.size > 1).map(([param]) => param);
  expect(ambiguousParams.filter((param) => !Object.hasOwn(PARAM_DESCRIPTIONS, param))).toEqual([]);
});

test.each([
  ["repository", "/srv/app is not inside a git repository"],
  ["branch", "/srv/app has no local branch topic"],
  ["model", "no model topic"],
])("the hint for a missing %s names no action the tool answers with unknown", (_missing, message) => {
  const hint = agentError({ code: "not_found", message }).split("next: ")[1];
  const shellCommand = /`factory [^`]+`/g;
  const toolCalls = Object.keys(ACTIONS).filter((name) => hint.replace(shellCommand, "").includes(name));
  expect(toolCalls.filter((name) => !(agentActions("supervisor") as string[]).includes(name))).toEqual([]);
});

test("an action whose cause cannot be read answers and stores no decision", async () => {
  const repo = makeRepo(true, "repo-unreadable-cause");
  const wave = `62000000-${RUN}-4000-8000-000000000003`;
  const origin = `unreadable-cause-session-${RUN}`;
  await createWave(declaration(wave, { repo, tag: "plan/o3", plan: null, branch: "main-plan-o3", origin }));
  await appendWaveEvent(wave, { kind: "tasks", tasks: [{ key: "a", title: "feat: Task a", request: "do a", after: [], id: `63000000-${RUN}-4000-8000-000000000001` }] });
  spyOn(ACTIONS["tasks.update"], "decides").mockRejectedValue(new Error("unreadable"));

  const { result } = await callFactoryTool({ action: "tasks.update", wave, key: "a", title: "feat: Task b" }, "supervisor", { origin });

  expect(result).toMatchObject({ key: "a", changed: true });
  expect(await readDecisions(origin)).toEqual([]);
});

test("a key as id means the orchestrator's own wave's task, and is refused with both tasks for a caller without one", async () => {
  const repo = makeRepo(true, "repo-key-as-id");
  const declareWithTask = async (n: number) => {
    const wave = `62000000-${RUN}-4000-8000-00000000001${n}`;
    const id = `63000000-${RUN}-4000-8000-00000000001${n}`;
    await createWave(declaration(wave, { repo, tag: `plan/k${n}`, plan: null, branch: `main-plan-k${n}`, origin: null }));
    await appendWaveEvent(wave, { kind: "tasks", tasks: [{ key: "kit", title: `feat: Kit ${n}`, request: `build kit ${n}`, after: [], id }] });
    return { wave, id };
  };
  const own = await declareWithTask(1);
  const other = await declareWithTask(2);
  const call = { action: "tasks.get", id: "kit", part: "brief" };

  const { result } = await callFactoryTool(call, "orchestrator", { wave: own.wave });
  expect(result).toMatchObject({ id: own.id });

  const refused = callFactoryTool(call, "supervisor", {});
  const namesBoth = expect.stringMatching(new RegExp(`${own.id} = kit .*${other.id} = kit `));
  await expect(refused).rejects.toMatchObject({ code: "invalid", message: namesBoth });
});

test("an orchestrator's tasks.retry acts on its own wave's task by key, and its decision is the declaring session's", async () => {
  const repo = makeRepo(true, "repo-orchestrator-retry");
  const declare = async (n: number, origin: string | null) => {
    const wave = `62000000-${RUN}-4000-8000-00000000000${n}`;
    await createWave(declaration(wave, { repo, tag: `plan/o${n}`, plan: null, branch: `main-plan-o${n}`, origin }));
    return wave;
  };
  const origin = `declaring-session-${RUN}`;
  const ownWave = await declare(1, origin);
  const otherWave = await declare(2, null);
  const record = await writeRestingTask(repo, "blocked", { wave: ownWave });
  await appendWaveEvent(ownWave, { kind: "tasks", tasks: [{ key: "a", title: "feat: Task a", request: "do a", after: [], id: record.id }] });
  await appendWaveEvent(ownWave, { kind: "task", key: "a", taskId: record.id, sessionId: record.sessionId });
  // A stand-in of the wave's runner holds its lock, so the retry's poke starts none.
  const stopWaveRunner = await liveWaveRunner(ownWave);
  const startRunner = stubTaskRunners();
  try {
    const params = { action: "tasks.retry", wave: otherWave, key: "a", message: "try the other way" };
    const { result } = await callFactoryTool(params, "orchestrator", { wave: ownWave, origin: "orchestrator-session" });
    expect((result as { id: string }).id).toBe(record.id);
    expect(sentCommands(startRunner)).toEqual([[record.id, "/factory retry"], [record.id, "/factory messages"]]);
    const waiting = await pendingMessages(postAddress({ role: "coder", wave: ownWave, key: "a" }));
    expect(waiting.map(({ message }) => [message.text, messageData(message).author])).toEqual([["try the other way", undefined]]);
    expect(await readDecisions(origin)).toHaveLength(1);
    expect(await readDecisions("orchestrator-session")).toEqual([]);

    const asOrchestrator = async (call: object) => (await callFactoryTool(call, "orchestrator", { wave: ownWave })).text;
    expect(await asOrchestrator({ action: "waves.get" })).toContain(`a  ${record.id.slice(0, 8)}  `);
    expect(await asOrchestrator({ action: "tasks.get", key: "a" })).toContain("part: brief | messages | checks | files");
    expect(await asOrchestrator({ action: "tasks.get", id: record.id, part: "brief" })).toContain("brief of task");
    expect(await asOrchestrator({ action: "waves.get", id: otherWave })).toContain("plan/o2");
  } finally {
    await stopWaveRunner();
  }
}, 30_000);
