/** A task session at its output stop limit, through the hooks `index.ts` registers in the stand-in for Pi, on a throwaway repo. */
import { expect, test } from "bun:test";
import { MAX_HAND_OVER_REFUSALS } from "../agents/hand-over.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { caseDir, makeRepo, TASK_AGENTS, useCoreFixture } from "../task/core-test-kit.ts";
import { useKeptCliSpecs } from "./cli-test-kit.ts";
import { loadExtension } from "./extension-test-kit.ts";
import { OUTPUT_LIMIT_REASON, OUTPUT_STOP_TYPE } from "../task/output-limits.ts";

useCoreFixture();
useKeptCliSpecs();

/** A Pi session whose branch holds a blocked task with a stop limit of 100 output tokens; `branch` is what Pi persisted. */
function session(cwd: string) {
  const settings = { branch: "main", maxRounds: 3, outputReportTokens: 0, outputStopTokens: 100 };
  const task = { title: "Add a", request: "add a", settings, agents: TASK_AGENTS, branch: "main", mainBranch: "main", baseSha: "x" };
  const branch: Record<string, unknown>[] = [
    { type: "custom", customType: "factory-task", data: task },
    { type: "custom", customType: "factory-round", data: { round: 1, trigger: "start" } },
    { type: "custom", customType: "factory-state", data: { state: "blocked", round: 1, reason: "max_rounds: gates" } },
  ];
  const flags = { aborts: 0 };
  const { emit, callTool } = loadExtension({
    cwd,
    sessionId: "output-limits-session",
    sessionFile: `${caseDir}/session.jsonl`,
    entries: () => branch,
    api: { appendEntry: (customType, data) => branch.push({ type: "custom", customType, data }) },
    context: { abort: () => void (flags.aborts += 1) },
  });
  const assistant = (tokens: number, toolNames: string[]) =>
    branch.push({ type: "message", message: { role: "assistant", usage: { output: tokens }, content: [{ type: "text", text: "work" }, ...toolNames.map((name) => ({ type: "toolCall", id: name, name, arguments: {} }))] } });
  const handOver = (params: object) => callTool("coder_done", params);
  return { branch, flags, emit: (name: string, event?: object) => emit(name, event) as any, assistant, handOver };
}

/** A step whose `coder_done` breaks the schema: Pi refuses it before it runs the tool, so only the step's end shows it. */
const malformedStep = () => ({
  outcome: "completed",
  message: { role: "assistant", content: [{ type: "toolCall", id: "malformed", name: "coder_done", arguments: { done: "half of a" } }] },
  toolResults: [{ toolCallId: "malformed", toolName: "coder_done", isError: true, content: [{ type: "text", text: 'Validation failed for tool "coder_done"' }] }],
  entries: [],
  continue: false,
});

/** Starts the task's round and lets the coder reach its stop limit. */
async function reachStopLimit(pi: ReturnType<typeof session>) {
  await pi.emit("session_start");
  await pi.emit("input", { text: "do a", source: "rpc" });
  await pi.emit("before_agent_start", { messageType: "user", systemPromptOptions: { sections: {} } });
  pi.assistant(150, ["read"]);
  const stop = await pi.emit("turn_end", { outcome: "completed", toolResults: [{}], entries: [], continue: false });
  pi.branch.push(...stop.entries);
  return stop;
}

test("at the stop limit the agent may still correct its coder_done, its other tool calls are refused and the task rests blocked with output limit", async () => {
  const pi = session(makeRepo());
  const stop = await reachStopLimit(pi);
  expect(stop.continue).toBe(true);
  expect(stop.entries).toEqual([expect.objectContaining({ type: "custom_message", customType: OUTPUT_STOP_TYPE })]);

  expect(await pi.emit("tool_call", { toolName: "write", input: {} })).toMatchObject({ block: true, terminate: true });
  pi.assistant(50, ["write"]);
  expect(await pi.emit("turn_end", { outcome: "completed", toolResults: [{}], entries: [], continue: false })).toBeUndefined();

  await pi.emit("turn_end", malformedStep());

  expect(await pi.emit("tool_call", { toolName: "coder_done", input: {} })).toBeUndefined();
  const report = { done: "half of a", open_points: ["the rest"] };
  const refused = await pi.handOver(report);
  expect([refused.isError, refused.terminate]).toEqual([true, undefined]);
  const unfinished = { files: [], next_steps: ["write the rest"] };
  expect(await pi.handOver({ ...report, unfinished })).toMatchObject({ terminate: true });

  const settle = await pi.emit("agent_before_settle", { outcome: "completed", entries: [], continue: false });
  expect(settle.continue).toBeUndefined();
  const handOvers = pi.branch.filter(({ customType }) => customType === "factory-hand-over");
  expect(handOvers).toEqual([expect.objectContaining({ data: { id: expect.any(String), round: 2, value: { ...report, unfinished } } })]);
  const { handOvers: facts } = await readRunFacts("all");
  expect(facts.map(({ malformed, refused }) => ({ malformed, refused }))).toEqual([{ malformed: 1, refused: 1 }]);
  expect(settle.entries).toContainEqual(expect.objectContaining({ customType: "factory-state", data: expect.objectContaining({ state: "blocked", reason: OUTPUT_LIMIT_REASON }) }));
});

test("a coder that keeps sending a malformed coder_done after the stop limit is ended, its task rests blocked with output limit", async () => {
  const pi = session(makeRepo());
  await reachStopLimit(pi);
  for (let refusals = 1; refusals < MAX_HAND_OVER_REFUSALS; refusals++) await pi.emit("turn_end", malformedStep());
  expect(pi.flags.aborts).toBe(0);

  const { entries } = await pi.emit("turn_end", malformedStep());
  pi.branch.push(...entries);
  expect(pi.flags.aborts).toBe(1);
  await pi.emit("agent_settled", { aborted: true });
  const states = pi.branch.filter(({ customType }) => customType === "factory-state");
  expect(states.at(-1)).toMatchObject({ data: { state: "blocked", reason: OUTPUT_LIMIT_REASON } });
  const { handOvers: facts } = await readRunFacts("all");
  expect(facts).toMatchObject([{ outcome: "refused", malformed: MAX_HAND_OVER_REFUSALS }]);
});
