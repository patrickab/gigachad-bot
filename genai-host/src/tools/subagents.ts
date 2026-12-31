/**
 * The `spawn_subagent` tool of app threads: a hidden session on the thread's folder for one task, over harness-bridge's
 * subagents. What a subagent may do is what tools the call gives it.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { AgentDefinition, BuiltinTool, Engine, HarnessId, Json, Model, SessionId, SessionSummary } from "harness-bridge";
import { openSubagents, RUNNING_LIMIT, type Subagent, type SubagentEngine, type Subagents } from "harness-bridge/subagents";
import type { ToolResult } from "harness-bridge/tools";
import type { Answer } from "../answer-schemas.ts";
import { modelOfAlias } from "../engine/modelAliases.ts";
import type { AppThreadTool } from "./deps.ts";
import { knownSession } from "./intercom.ts";

export const SPAWN_SUBAGENT_TOOL_NAME = "spawn_subagent";
const ROUTE = "/tools/subagents";
const STORE_FILE = "subagents.sqlite";
const REPORTS_DIRECTORY = "subagent-reports";
const GRANTABLE_TOOLS = ["read", "grep", "find", "ls", "bash", "edit", "write"] as const satisfies readonly BuiltinTool[];
const DEFAULT_TOOLS: readonly GrantableTool[] = ["read", "grep", "find", "ls", "bash"];
const MAX_TITLE_CHARACTERS = 80;
const WAIT_LIMIT_MS = 15 * 60_000;

type GrantableTool = (typeof GRANTABLE_TOOLS)[number];
type SpawnInput = { title: string; task: string; model?: string; tools: readonly GrantableTool[]; shouldWait: boolean };
/** What every subagent in `workspace` gets, before its call says more. */
type BaseDefinition = (workspace: string, harness: HarnessId) => Promise<AgentDefinition>;
type HostEngine = SubagentEngine & Pick<Engine, "getSession" | "harnesses">;

/** A call the agent has to change; its message says how. */
class Refusal extends Error {}

const DESCRIPTION = [
  "Start a subagent: another agent that does one task in your folder and gives you one report.",
  `It knows nothing of this conversation, so the task has to say everything. At most ${RUNNING_LIMIT} of yours run at once, more queue.`,
  "Without `wait` the call answers at once: go on or end your turn, never poll. The reports come by themselves, and the last one wakes you, so start subagents that belong together in one go.",
  "Subagents share your folder: give `edit` or `write` only when no other of them, nor you, changes the same files.",
].join(" ");

const INPUT_SCHEMA = {
  type: "object",
  properties: {
    title: { type: "string", description: "A few words the user recognizes the task by" },
    task: { type: "string", description: "The whole task: goal, what you know already, limits, and what to report" },
    model: { type: "string", description: "Model id, with or without its provider, or a family, e.g. sonnet for its newest version; default: your own model" },
    tools: {
      type: "array",
      items: { type: "string", enum: [...GRANTABLE_TOOLS] },
      description: `What it may use; default: ${DEFAULT_TOOLS.join(", ")}. Without edit and write it is told to change nothing`,
    },
    wait: { type: "boolean", description: "true: answer with the report, after 15 minutes at the latest" },
  },
  required: ["title", "task"],
} satisfies { [key: string]: Json };

export type ThreadSubagents = Subagents & {
  tool: AppThreadTool;
  /** Answers the backend: a thread's subagents, one's report, the threads some still work for, and cancelling a thread's. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
};

/** `stateDirectory` holds the store and the reports. `hostName`: whom a thread's transcript names as a report's source. */
export async function openThreadSubagents(engine: HostEngine, stateDirectory: string, hostName: string, baseDefinition: BaseDefinition): Promise<ThreadSubagents> {
  const subagents = await openSubagents({
    engine,
    statePath: join(stateDirectory, STORE_FILE),
    reportsDirectory: join(stateDirectory, REPORTS_DIRECTORY),
    hostName,
  });
  return { ...subagents, tool: spawnTool(engine, subagents, baseDefinition), handle: (request, url) => handleRequest(subagents, request, url) };
}

async function handleRequest(subagents: Subagents, request: Request, url: URL): Promise<Response | undefined> {
  const thread = (url.searchParams.get("session") ?? "") as SessionId;
  if (request.method === "POST" && url.pathname === `${ROUTE}/cancel`) {
    await subagents.cancelAll(thread);
    return new Response(null, { status: 204 });
  }
  if (request.method !== "GET") return undefined;
  if (url.pathname === `${ROUTE}/busy-threads`) return Response.json(subagents.busyParents());

  const ofThread = subagents.list(thread);
  if (url.pathname === ROUTE) return Response.json(ofThread.map(subagentRow));
  if (url.pathname !== `${ROUTE}/report`) return undefined;
  const reportPath = ofThread.find(({ id }) => id === url.searchParams.get("id"))?.reportPath;
  if (reportPath === undefined) return Response.json({ error: "This subagent has no report" }, { status: 404 });
  return Response.json({ text: await readFile(reportPath, "utf8") } satisfies Answer<"SubagentReport">);
}

function subagentRow({ id, title, model, state, createdAt, endedAt, error }: Subagent): Answer<"SubagentRow"> {
  return { id, title, model, state, createdAt, endedAt: endedAt ?? null, error: error ?? null };
}

function spawnTool(engine: HostEngine, subagents: Subagents, baseDefinition: BaseDefinition): AppThreadTool {
  return {
    name: SPAWN_SUBAGENT_TOOL_NAME,
    description: DESCRIPTION,
    inputSchema: INPUT_SCHEMA,
    isForAppThreadsOnly: true,
    call: async (input, { session, signal }) => {
      try {
        return await spawn({ engine, subagents, baseDefinition }, session, parsedInput(input), signal);
      } catch (error) {
        if (error instanceof Refusal) return { text: error.message, isError: true };
        throw error;
      }
    },
  };
}

type SpawnDeps = { engine: HostEngine; subagents: Subagents; baseDefinition: BaseDefinition };

async function spawn({ engine, subagents, baseDefinition }: SpawnDeps, caller: SessionId, input: SpawnInput, signal: AbortSignal): Promise<ToolResult> {
  const parent = await knownSession(engine, caller);
  if (parent === undefined) throw new Refusal("Only a session of the app can start subagents");

  const definition = await baseDefinition(parent.workspace, parent.harness);
  const { id, title, model, state } = subagents.start({
    parent: caller,
    title: input.title,
    task: input.task,
    run: {
      agent: { ...definition, systemPrompt: systemPrompt(parent.workspace, input.tools), tools: [...input.tools] },
      harness: parent.harness,
      model: input.model === undefined ? parent.model : await namedModel(engine, parent, input.model),
      ...(input.model === undefined && parent.thinking !== null ? { thinking: parent.thinking } : {}),
      workspace: parent.workspace,
      isReadOnly: parent.isReadOnly,
    },
  });
  const started = `Subagent "${title}" on ${model} is ${state}.`;
  if (!input.shouldWait) return { text: `${started} Its report comes by itself.` };

  const report = await subagents.waitForReport(id, AbortSignal.any([signal, AbortSignal.timeout(WAIT_LIMIT_MS)]));
  return { text: report ?? `${started} It has not ended yet: its report comes by itself.` };
}

function parsedInput({ title, task, model, tools = [...DEFAULT_TOOLS], wait = false }: { [key: string]: Json }): SpawnInput {
  if (typeof title !== "string" || title.trim() === "") throw new Refusal("`title` must be a few words");
  if (typeof task !== "string" || task.trim() === "") throw new Refusal("`task` must say what the subagent does");
  if (model !== undefined && (typeof model !== "string" || model.trim() === "")) throw new Refusal("`model` must be a model id or a part of one");
  if (!Array.isArray(tools) || !tools.every(isGrantableTool)) {
    throw new Refusal(`\`tools\` must be a list of ${GRANTABLE_TOOLS.join(", ")}`);
  }
  if (typeof wait !== "boolean") throw new Refusal("`wait` must be true or false");
  return { title: title.trim().slice(0, MAX_TITLE_CHARACTERS), task, model, tools, shouldWait: wait };
}

function isGrantableTool(tool: Json): tool is GrantableTool {
  return (GRANTABLE_TOOLS as readonly Json[]).includes(tool);
}

/** The model `wanted` names by id, full name, family or a part only one model has; the parent's provider goes first. */
async function namedModel(engine: HostEngine, parent: SessionSummary, wanted: string): Promise<Model["id"]> {
  const models = (await engine.harnesses()).find(({ id }) => id === parent.harness)?.models ?? [];
  const exact = models.find(({ id }) => id === wanted);
  if (exact !== undefined) return exact.id;

  const name = wanted.trim().toLowerCase();
  const provider = `${parent.model.split("/")[0]}/`;
  const isOfParentProvider = ({ id }: Pick<Model, "id">) => id.startsWith(provider);
  const ids = models.map(({ id }) => id);
  const named = modelOfAlias(models.filter(isOfParentProvider).map(({ id }) => id), name) ?? modelOfAlias(ids, name);
  if (named !== undefined) return named;

  const matching = models.filter(({ id, label }) => id.toLowerCase().includes(name) || label.toLowerCase().includes(name));
  const ofParentProvider = matching.filter(isOfParentProvider);
  const [match, ...others] = ofParentProvider.length > 0 ? ofParentProvider : matching;
  if (match === undefined) throw new Refusal(`No model is named ${wanted}; leave \`model\` out for your own, ${parent.model}`);
  if (others.length > 0) throw new Refusal(`${wanted} names several models, use one id: ${[match, ...others].map(({ id }) => id).join(", ")}`);
  return match.id;
}

function systemPrompt(workspace: string, tools: readonly GrantableTool[]): string {
  const mayChangeFiles = tools.includes("edit") || tools.includes("write");
  return [
    `You are a subagent: another agent gave you one task in ${workspace}. Nobody can answer questions, so decide what is open yourself and say so.`,
    mayChangeFiles
      ? "Others may work in the same folder: change only the files your task names, and never commit."
      : "Change no file and run no command that changes anything.",
    "Your last message is your report and all the other agent gets: the result first, then evidence with file paths and lines, then what you could not find out or do.",
  ].join("\n\n");
}
