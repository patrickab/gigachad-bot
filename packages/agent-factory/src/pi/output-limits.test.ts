/** A task session at its output stop limit, through the hooks `index.ts` registers, against a fake `pi`/`ctx` on a throwaway repo. */
import { afterAll, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import factory from "./index.ts";
import { restoreEnv } from "../base/base-test-kit.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { TASK_AGENTS } from "../task/core-test-kit.ts";
import { useKeptCliSpecs } from "./cli-test-kit.ts";
import { OUTPUT_LIMIT_REASON, OUTPUT_STOP_TYPE } from "../task/output-limits.ts";

const savedEnv = { ...process.env };
afterAll(() => restoreEnv(savedEnv));
useKeptCliSpecs();
process.env.GIT_CONFIG_GLOBAL = "/dev/null";
process.env.GIT_CONFIG_SYSTEM = "/dev/null";
const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-output-limits-test-")));
process.env.PI_CODING_AGENT_DIR = join(scratch, "agent");
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

function worktreeWithTask(): string {
  const repo = join(scratch, "repo");
  const git = (...args: string[]) => execFileSync("git", ["-C", repo, ...args], { stdio: "ignore" });
  execFileSync("git", ["init", "--quiet", "--initial-branch", "main", repo], { stdio: "ignore" });
  git("config", "user.name", "Factory Test");
  git("config", "user.email", "factory@test.invalid");
  writeFileSync(join(repo, "factory.yaml"), "gates: []\n");
  git("add", "-A");
  git("commit", "--quiet", "-m", "base");
  return repo;
}

type Handler = (event: any, ctx: any) => unknown;

/** A Pi session whose branch holds a blocked task with a stop limit of 100 output tokens; `branch` is what Pi persisted. */
function session(cwd: string) {
  const handlers = new Map<string, Handler>();
  const tools = new Map<string, { execute: (...args: unknown[]) => Promise<any> }>();
  const settings = { branch: "main", maxRounds: 3, outputReportTokens: 0, outputStopTokens: 100 };
  const task = { title: "Add a", request: "add a", settings, agents: TASK_AGENTS, branch: "main", mainBranch: "main", baseSha: "x" };
  const branch: Record<string, unknown>[] = [
    { type: "custom", customType: "factory-task", data: task },
    { type: "custom", customType: "factory-round", data: { round: 1, trigger: "start" } },
    { type: "custom", customType: "factory-state", data: { state: "blocked", round: 1, reason: "max_rounds: gates" } },
  ];
  const pi = {
    registerCommand: () => undefined,
    registerMessageRenderer: () => undefined,
    registerEntryRenderer: () => undefined,
    registerShortcut: () => undefined,
    registerTool: (tool: { name: string; execute: (...args: unknown[]) => Promise<any> }) => tools.set(tool.name, tool),
    on: (name: string, handler: Handler) => handlers.set(name, handler),
    appendEntry: (customType: string, data: unknown) => branch.push({ type: "custom", customType, data }),
    sendUserMessage: () => undefined,
    sendMessage: () => undefined,
    setModel: async () => true,
  };
  const ctx = {
    cwd,
    isIdle: () => true,
    abort: () => undefined,
    hasPendingMessages: () => false,
    ui: { setStatus: () => undefined, notify: () => undefined },
    model: undefined,
    modelRegistry: { find: () => undefined },
    sessionManager: { getSessionId: () => "output-limits-session", getSessionFile: () => join(scratch, "session.jsonl"), getBranch: () => branch, getEntries: () => branch },
  };
  factory(pi as unknown as ExtensionAPI);
  const emit = (name: string, event: unknown = {}) => handlers.get(name)?.(event, ctx) as any;
  const assistant = (tokens: number, toolNames: string[]) =>
    branch.push({ type: "message", message: { role: "assistant", usage: { output: tokens }, content: [{ type: "text", text: "work" }, ...toolNames.map((name) => ({ type: "toolCall", id: name, name, arguments: {} }))] } });
  const handOver = (params: object) => tools.get("coder_done")!.execute("call", params, undefined, undefined, ctx);
  return { branch, emit, assistant, handOver };
}

test("at the stop limit the agent may still correct its coder_done, its other tool calls are refused and the task rests blocked with output limit", async () => {
  const pi = session(worktreeWithTask());
  await pi.emit("session_start");
  await pi.emit("input", { text: "do a", source: "rpc" });
  await pi.emit("before_agent_start", { messageType: "user", systemPromptOptions: { sections: {} } });

  pi.assistant(150, ["read"]);
  const stop = await pi.emit("turn_end", { outcome: "completed", toolResults: [{}], entries: [], continue: false });
  expect(stop.continue).toBe(true);
  expect(stop.entries).toEqual([expect.objectContaining({ type: "custom_message", customType: OUTPUT_STOP_TYPE })]);
  pi.branch.push(...stop.entries);

  expect(await pi.emit("tool_call", { toolName: "write", input: {} })).toMatchObject({ block: true, terminate: true });
  pi.assistant(50, ["write"]);
  expect(await pi.emit("turn_end", { outcome: "completed", toolResults: [{}], entries: [], continue: false })).toBeUndefined();

  // Pi refuses a call that breaks the schema before it runs the tool: only the step's end shows it.
  const message = { role: "assistant", content: [{ type: "toolCall", id: "malformed", name: "coder_done", arguments: { done: "half of a" } }] };
  const toolResult = { toolCallId: "malformed", toolName: "coder_done", isError: true, content: [{ type: "text", text: 'Validation failed for tool "coder_done"' }] };
  await pi.emit("turn_end", { outcome: "completed", message, toolResults: [toolResult], entries: [], continue: false });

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
