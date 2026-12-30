/**
 * The agent tool table: every factory tool an engine thread may get, Pi-free, by name. The tool server
 * (`agents/tool-server-runner.ts`) serves it and `agent-call.ts` runs one of its tools for a thread.
 * - A tool reads its agent values (`agent-values.ts`) from the thread record at each call; `cwd` and `sessionId` come
 *   from the call, never from the model. A tool several roles share tells them apart by `AGENT_VALUE.agentRole`
 * - The map tools log the thread record's factory session, not the call's engine id
 * - A throw inside a tool is an `isError` result naming the tool
 * - `report_finding` is listed with the categories of the thread's record, which its calls are checked against
 *   (`plan/report-finding.ts`)
 * - `factory` here is the thread's: its role is the thread record's, and `listingFor` lists each role the description
 *   and schema of its actions; the CLI child refuses an action outside the caller's role and scopes the orchestrator to
 *   its wave
 * - A thread's calls of the tools marked `inOrder` take effect in the order the model wrote them: the agents' tool
 *   server orders them (`harness-bridge/tools`)
 * - `factory` reads its schema from the checkout's CLI on first use (getters): `agent-call.ts` loads the table for every
 *   call and never needs it
 * - A coder thread (coder or documenter) finds its task by the thread record's `AGENT_VALUE.taskId`
 * - `app` claims a warm app of the repository for the agent's folder (`pool/app-claims.ts`)
 * - `browser` drives only the app the folder claimed, else the running preview of a review (`task/review-browser.ts`
 *   holds its limits); refused without either. A call takes one command or several and answers screenshots as `images`
 * - `app` and `browser` calls also take turns per folder (`inFolderTurn`), since `inOrder` waits only 60 s for a claim
 * - A contract an agent hands over with is a tool of the table (`hand-over-tool.ts`)
 * - `SUPERVISOR_AGENT_TOOLS`, the table of a thread bound as supervisor (its supervisor binding): `factory` with the
 *   supervisor's schema, `brainstorm` as Pi's supervisor tool (`brainstorm-session.ts`) with its plan approval; both run
 *   as the session's (`origin`), the brainstorm only once `brainstorm.open` marked it; each answer carries the
 *   session's brainstorm digest at its head once (`threadSupervisorDigest`), told only when the tool did not throw
 */
import { readFileSync } from "node:fs";
import { arr, int, map, obj, oneOf, opt, str, unknown, type Schema, type Static } from "harness-bridge/schema";
import { headCommit } from "memory-store/repo-map";
import { findingCategories } from "memory-store/report-finding";
import type { ToolImage } from "harness-bridge/tools";
import { readScout } from "../agents/scouts.ts";
import { ROLES, roleTools, type ToolRole } from "../agents/agent-roles.ts";
import { readThreadRecord } from "../agents/tool-server.ts";
import { git } from "../base/git.ts";
import { appLines, appSlotsOf, inFolderTurn, releaseApps, serveApp, visitedApp } from "../pool/app-claims.ts";
import { readTask, type TaskRecord } from "../task/tasks.ts";
import { brainstormOf, brainstormSession, openBrainstorm } from "../plan/brainstorm.ts";
import { BRAINSTORM_TOOL, supervisorBrainstormTool, threadSupervisorDigest } from "./brainstorm-session.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { CommandRunner, runCommand } from "../base/run.ts";
import { BROWSER_COMMANDS, runReviewBrowser } from "../task/review-browser.ts";
import { readDiffText } from "../task/reviewer.ts";
import { factoryToolError } from "../views/agent-view.ts";
import { writePlanContract, writeWaveContract, type AppliedContract } from "../wave/contracts.ts";
import { noteToSupervisor } from "../wave/wave-store.ts";
import { reportFindingTool, reportThreadFinding, threadFindingCategories } from "../plan/report-finding.ts";
import { GIT_TOOL } from "./git-tool.ts";
import { HAND_OVER_TOOLS } from "./hand-over-tool.ts";
import { MAP_TOOL_SPECS, mapToolContext, taskMapContext, type MapTool, type MapToolContext } from "./map-tools.ts";
import { createScoutTracker, describeFactoryAgentSpawnTool, FACTORY_AGENT_SPAWN_TOOL, spawnForFactoryAgent } from "./spawn-subagent-tool.ts";
import { callFactoryToolChild, cliJsonSync, FACTORY_TOOL_NAME, toolFailureLine } from "./factory-call.ts";
import { AGENT_VALUE, agentChildEnv, agentValue, isScoutPi, requiredAgentValue, type AgentValueName } from "../base/agent-values.ts";

export type AgentToolCall = { cwd: string; sessionId: string; signal: AbortSignal };
export type AgentToolResult = { text: string; isError: boolean; images?: ToolImage[] };

export type AgentToolListing = { description: string; parameters: Schema };

/**
 * `parameters`: a JSON schema of type object. `listingFor` and `inOrder` serve the tool server only
 * (`harness-bridge/tools`); `session` is undefined when no thread asks.
 */
export interface AgentTool {
  name: string;
  description: string;
  parameters: Schema;
  listingFor?(role: string, session: string | undefined): AgentToolListing | Promise<AgentToolListing>;
  inOrder?: boolean;
  // Method syntax: a tool names its own parameter type.
  execute(params: Record<string, unknown>, call: AgentToolCall): Promise<AgentToolResult>;
}

export const NOTIFY_TOOL = "notify_supervisor";

/** Whose reviewer this is: the wave, the task under review (null: none) and the plan store (null: none). */
interface ReviewerIds {
  wave: string;
  task: string | null;
  plan: string | null;
}

// Read at each use: every call is its own thread's.
const orchestratorIds = {
  get wave() {
    return requiredAgentValue(AGENT_VALUE.orchestratorWave);
  },
  get plan() {
    return requiredAgentValue(AGENT_VALUE.orchestratorPlan);
  },
};
const reviewerIds: ReviewerIds = {
  get wave() {
    return requiredAgentValue(AGENT_VALUE.reviewWave);
  },
  get task() {
    return agentValue(AGENT_VALUE.reviewTask) || null;
  },
  get plan() {
    return agentValue(AGENT_VALUE.reviewPlan) || null;
  },
};
const architectStore = () => requiredAgentValue(AGENT_VALUE.architectPlan);

/** `read()` once, on first use. */
function once<Value>(read: () => Value): () => Value {
  let value: { read: Value } | undefined;
  return () => (value ??= { read: read() }).read;
}

const failure = (error: unknown): AgentToolResult => ({ text: factoryToolError(error), isError: true });
const isBlank = (value: string) => value.trim() === "";

/** A scout's map context: store, commit and directory from its values, its declaration from its record. */
async function scoutMapContext({ cwd, sessionId }: AgentToolCall): Promise<MapToolContext> {
  const mapStore = agentValue(AGENT_VALUE.scoutMapStore);
  const commit = agentValue(AGENT_VALUE.scoutCommit);
  const scoutDir = agentValue(AGENT_VALUE.scoutDir);
  if (!mapStore || !commit || !scoutDir) throw new Error("the map tools run only in a scout (no map store, commit or scout directory in its values)");
  const { declaration } = await readScout(scoutDir);
  const role = "scout";
  const author = { role, id: declaration.id };
  return { role, author, plan: declaration.plan, session: sessionId, store: mapStore, commit, cwd, scoutDir, writes: declaration.params.writes };
}

/** The task of a coder thread; null for any other agent. */
async function threadTask(): Promise<TaskRecord | null> {
  const id = agentValue(AGENT_VALUE.taskId);
  return id ? readTask(id) : null;
}

/** `map_write`'s context: a coder's or a scout's. */
async function mapWriteContext(call: AgentToolCall): Promise<MapToolContext> {
  const task = await threadTask();
  return task === null ? scoutMapContext(call) : taskMapContext(task, call.cwd, call.sessionId);
}

/** `map_read`'s context: a coder's or a scout's own, the orchestrator's worktree or the reviewer's or architect's cwd at their HEAD. */
async function mapReadContext(call: AgentToolCall): Promise<MapToolContext> {
  const task = await threadTask();
  if (task !== null) return taskMapContext(task, call.cwd, call.sessionId);
  if (agentValue(AGENT_VALUE.scoutMapStore)) return scoutMapContext(call);
  const session = call.sessionId;
  const role = agentValue(AGENT_VALUE.agentRole);
  if (role === "orchestrator") {
    const worktree = requiredAgentValue(AGENT_VALUE.orchestratorWorktree);
    const agent = { role, author: { role, id: orchestratorIds.wave }, plan: orchestratorIds.plan, session };
    return mapToolContext(worktree, await headCommit(worktree), agent);
  }
  if (role === "reviewer") {
    // A workspace's review belongs to no wave
    const id = agentValue(AGENT_VALUE.reviewWave) || requiredAgentValue(AGENT_VALUE.reviewWorkspace);
    return mapToolContext(call.cwd, await headCommit(call.cwd), { role, author: { role, id }, plan: reviewerIds.plan, session });
  }
  if (role === "architect") {
    const store = architectStore();
    return mapToolContext(call.cwd, await headCommit(call.cwd), { role, author: { role, id: store }, plan: store, session });
  }
  throw new FactoryError("refused", "map_read runs only in a coder, a scout, a reviewer, an orchestrator or an architect");
}

/** The call with the agent's factory session for the engine's thread id; a thread of an older release records none. */
async function inFactorySession(call: AgentToolCall): Promise<AgentToolCall> {
  const record = await readThreadRecord(call.sessionId);
  return { ...call, sessionId: record?.session?.id ?? call.sessionId };
}

function mapTool<Params extends Record<string, unknown>>(name: string, { run, ...definition }: MapTool<Params, MapToolContext>, context: (call: AgentToolCall) => Promise<MapToolContext>): AgentTool {
  return {
    name,
    ...definition,
    async execute(params: Params, call) {
      const result = await run(params, await context(await inFactorySession(call)));
      return { text: result.content.map((part) => part.text).join("\n"), isError: result.isError === true };
    },
  };
}

const READ_DIFF_PARAMS = obj({
  paths: opt(arr(str(), { description: "Only these files or directories" })),
  part: opt(int({ minimum: 1, description: "Which part of the diff; default 1, which starts with every changed file and the part it is in" })),
});
const READ_DIFF_TOOL: AgentTool = {
  name: "read_diff",
  description: "The diff under review in parts: part 1 lists every changed file, then the patch starts (lockfiles last). A long diff has more parts: read all of them, several calls at once if you like. paths: only these files or directories.",
  parameters: READ_DIFF_PARAMS,
  async execute({ paths, part }: Static<typeof READ_DIFF_PARAMS>) {
    const diffFile = agentValue(AGENT_VALUE.reviewDiff);
    if (!diffFile) return { text: "read_diff: this agent reviews no diff", isError: true };
    return { text: readDiffText(readFileSync(diffFile, "utf8"), paths, part), isError: false };
  },
};

const BROWSER_CALL_PARAMS = {
  command: oneOf(BROWSER_COMMANDS, { description: "One agent-browser command" }),
  args: opt(arr(str(), { description: "Its arguments: open takes a URL or path of the preview; refs (@e1) and selectors as agent-browser takes them; no global flags" })),
};
const BROWSER_PARAMS = obj({
  command: opt(BROWSER_CALL_PARAMS.command),
  args: BROWSER_CALL_PARAMS.args,
  commands: opt(arr(obj(BROWSER_CALL_PARAMS), { minItems: 1, description: "Several commands, run in order until one fails; instead of `command` and `args`" })),
});
const BROWSER_TOOL: AgentTool = {
  name: "browser",
  description: [
    "agent-browser commands on the app you claimed, else on the running preview of the change under review; refused without either.",
    "- Pass `command` (one) or `commands` (several, run in order until one fails). Put steps you already know into one call, e.g. open, wait, screenshot, console, errors; start a new call where the next step depends on what you see, such as the refs of a new snapshot",
    `- Commands: ${BROWSER_COMMANDS.join(", ")}`,
    "- an argument starting with `-` (e.g. a value `-5`) is refused: record such a check as not_checked, do not retry",
    "- open: without an argument the app's start page; else a URL of its origin or a path resolved against its URL; no other origin",
    "- snapshot is compact (add -i for interactive elements only); screenshot (optionally --full) answers the image and the JPEG's path",
    "- drag <source> <target>: a real pointer drag between refs or selectors",
    "- viewport <width> <height>: whole CSS pixels, e.g. 390 844 for a phone; holds until the next claim or preview",
    "- keyboard <text>: types into the focused element without a selector, e.g. an editor, or a terminal after `focus` on its \"Terminal input\"; a terminal's text (Neovim, shell) is not in the snapshot, read it from a screenshot",
  ].join("\n"),
  parameters: BROWSER_PARAMS,
  inOrder: true,
  async execute(params: Static<typeof BROWSER_PARAMS>, { cwd, signal }) {
    const folder = await claimFolder(cwd);
    return inFolderTurn(folder, signal, async () => {
      const claim = await visitedApp(runCommand, folder);
      const claimValues: Partial<Record<AgentValueName, string>> | null = claim && { [AGENT_VALUE.reviewPreviewUrl]: claim.url, [AGENT_VALUE.reviewBrowserSession]: claim.session, [AGENT_VALUE.reviewScreenshots]: claim.screenshots };
      return runReviewBrowser(params, claimValues ? (name) => claimValues[name] : agentValue, runCommand, cwd, signal);
    });
  },
};

const APP_ACTIONS = ["list", "claim", "refresh", "release"] as const;
const APP_PARAMS = obj({
  action: oneOf(APP_ACTIONS, { description: "What to do" }),
  app: opt(str({ description: "The app's name, for claim and refresh; may be left out when the repository has one app" })),
});
const APP_TOOL_DESCRIPTION = [
  "Run an app of this repository with your current files, uncommitted ones included, and check it with the browser tool or over its URL.",
  "- claim: gives you a running app and answers its URL and links to its sample content; its data is fresh and yours alone",
  "- refresh: brings it to your files after you edited them, keeping its data",
  "- release: frees it for other agents. Claim right before you test and release right after: warm apps are few",
  "- an error of your code comes back with the log: fix it, then refresh",
  "- list: the apps there are",
].join("\n");

/** The folder whose files and claim an agent's app calls mean: its worktree's top. */
async function claimFolder(cwd: string): Promise<string> {
  return (await git(runCommand, cwd, ["rev-parse", "--show-toplevel"])).trim();
}

/** `serveApp` in the folder's turn; an abort ends the pool's command, which would otherwise hold the turn for minutes. */
function serveAppInTurn(folder: string, action: "claim" | "refresh", app: string, signal: AbortSignal): ReturnType<typeof serveApp> {
  const commands = new CommandRunner();
  signal.addEventListener("abort", () => commands.cancel(), { once: true });
  return inFolderTurn(folder, signal, () => serveApp(commands.run, folder, action, app));
}

const APP_TOOL: AgentTool = {
  name: "app",
  description: APP_TOOL_DESCRIPTION,
  parameters: APP_PARAMS,
  inOrder: true,
  async execute({ action, app }: Static<typeof APP_PARAMS>, { cwd, signal }) {
    const folder = await claimFolder(cwd);
    if (action === "release") {
      const isReleased = await inFolderTurn(folder, signal, () => releaseApps(runCommand, folder));
      return { text: isReleased ? "released" : "you hold no app", isError: false };
    }
    const lines = appLines(appSlotsOf(folder));
    if (action === "list") return { text: lines.join("\n") || "This repository declares no apps", isError: false };
    const names = Object.keys(appSlotsOf(folder)?.apps ?? {});
    const name = app ?? (names.length === 1 ? names[0] : undefined);
    if (name === undefined || !names.includes(name)) throw new FactoryError("refused", `name one of the apps:\n${lines.join("\n") || "none declared"}`);
    const served = await serveAppInTurn(folder, action, name, signal);
    const answer = `${name} serves your current files at ${served.url} (${served.seconds} s)`;
    const links = (served.links ?? []).map((link) => `- ${link.name}: ${link.url}`);
    return { text: [answer, ...links].join("\n"), isError: false };
  },
};

const NOTIFY_PARAMS = obj({ text: str({ description: "What the supervisor should know, short" }) });
/** `notify_supervisor` of the reviewer `ids` names: one quiet notice; the review goes on. */
function notifySupervisorTool(ids: ReviewerIds): AgentTool {
  return {
    name: NOTIFY_TOOL,
    description:
      "Tell the supervisor something about the plan while the wave can still be changed (a contract that does not fit, a task the wave lacks). One notice, as information; it returns at once and the review goes on.",
    parameters: NOTIFY_PARAMS,
    async execute({ text }: Static<typeof NOTIFY_PARAMS>) {
      if (isBlank(text)) return { text: `${NOTIFY_TOOL}: text must not be empty`, isError: true };
      try {
        await noteToSupervisor(ids.wave, text, ids.task);
        return { text: "The supervisor gets the notice. Go on with the review.", isError: false };
      } catch (error) {
        return failure(error);
      }
    },
  };
}

const CONTRACT_WRITE_PARAMS = obj({
  name: str({ description: "The contract's name (A-Z a-z 0-9 . _ -)" }),
  op: map(unknown(), {
    description:
      "{op: add | update | retire | write_doc, path?, id?, description?, version?, text?}: path names the fact inside a directory contract (A-Z a-z 0-9 . _ - /); id is needed for update/retire only when the path holds several facts; description is optional, a new fact path gets a default; write_doc takes text and, on an existing document, version",
  }),
});

/** One fact op on a contract of the plan: the orchestrator's lists it on its wave, the architect's on none. */
function writeContract(name: string, op: unknown): Promise<AppliedContract> {
  const role = agentValue(AGENT_VALUE.agentRole);
  if (role === "orchestrator") return writeWaveContract(orchestratorIds.wave, orchestratorIds.plan, name, op);
  if (role === "architect") return writePlanContract(architectStore(), name, op);
  throw new FactoryError("refused", "only the orchestrator and the architect write contracts");
}

const CONTRACT_WRITE_TOOL: AgentTool = {
  name: "contract_write",
  description: [
    "One memory-store op on a contract of the plan (the contract is created when new):",
    "- add, update or retire one fact of a directory contract",
    "- write_doc: the text of a document contract; a new name creates it (not `wave-...`, a wave's own contract); a later call replaces its text and needs the version of the text it was made from (`[version ...]` above it in your brief, or the last write's answer)",
    "- The waves listing the contract work by it from then on; pending tasks read it at their start",
  ].join("\n"),
  parameters: CONTRACT_WRITE_PARAMS,
  inOrder: true,
  async execute(params: Static<typeof CONTRACT_WRITE_PARAMS>) {
    const name = params.name.replace(/\.md$/, "");
    if (isBlank(name)) return { text: "contract_write: name must not be empty", isError: true };
    try {
      const { fact, version } = await writeContract(name, params.op);
      const written = fact === undefined ? `version ${version}` : `${fact.path}, fact id ${fact.id}`;
      return { text: `Contract ${name} written: ${written}.`, isError: false };
    } catch (error) {
      return failure(error);
    }
  },
};

const defaultFindingCategories = findingCategories({ isFactoryAgent: true });
const REPORT_FINDING: AgentTool = {
  ...reportFindingTool(defaultFindingCategories),
  async listingFor(_role, session) {
    return reportFindingTool(session === undefined ? defaultFindingCategories : await threadFindingCategories(session));
  },
  async execute(params, { cwd, sessionId }) {
    return { text: await reportThreadFinding(params, sessionId, cwd), isError: false };
  },
};

const threadScouts = createScoutTracker({ isCoder: () => true, holds: () => false });
const SPAWN_SUBAGENT_TOOL: AgentTool = {
  ...FACTORY_AGENT_SPAWN_TOOL,
  get description() {
    return describeFactoryAgentSpawnTool();
  },
  async execute(params, { cwd, sessionId, signal }) {
    if (isScoutPi()) return { text: "a scout starts no scout", isError: true };
    try {
      const { text } = await spawnForFactoryAgent(threadScouts, params, signal, { cwd, origin: sessionId });
      return { text, isError: false };
    } catch (error) {
      return { text: toolFailureLine(error), isError: true };
    }
  },
};
const factorySpecs = new Map<string, AgentToolListing>();

/** The description and schema of the `factory` tool a session of `role` gets. */
function factorySpec(role: string): AgentToolListing {
  const spec = factorySpecs.get(role) ?? cliJsonSync<AgentToolListing>(["--tool-spec"], { ...agentChildEnv(), [AGENT_VALUE.agentRole]: role });
  factorySpecs.set(role, spec);
  return spec;
}

/** The `factory` tool, described as `listedRole`'s, of a caller whose role `roleOf` tells by its session. */
function factoryTool(listedRole: ToolRole, roleOf: (session: string) => Promise<ToolRole>): AgentTool {
  return {
    name: FACTORY_TOOL_NAME,
    get description() {
      return factorySpec(listedRole).description;
    },
    get parameters() {
      return factorySpec(listedRole).parameters;
    },
    async execute(params, { cwd, sessionId, signal }) {
      const role = await roleOf(sessionId);
      try {
        const { text } = await callFactoryToolChild({ params, role, cwd, origin: sessionId, signal });
        return { text, isError: false };
      } catch (error) {
        return { text: toolFailureLine(error), isError: true };
      }
    },
  };
}

async function threadRole(session: string): Promise<ToolRole> {
  const record = await readThreadRecord(session);
  if (record === null) throw new FactoryError("refused", `no factory thread record for session ${session}`);
  return record.role as ToolRole;
}

// The orchestrator's description stands where no role is asked for; `Object.assign` keeps the lazy getters.
const THREAD_FACTORY_TOOL = Object.assign(factoryTool("orchestrator", threadRole), { listingFor: factorySpec, inOrder: true });
const SUPERVISOR_FACTORY_TOOL = factoryTool("supervisor", async () => "supervisor");

// Schema and description are the same for every repository: read from a brainstorm of none, which touches no disk.
const supervisorBrainstormSpec = once(() => supervisorBrainstormTool(brainstormOf("", null), ""));
const SUPERVISOR_BRAINSTORM_TOOL: AgentTool = {
  name: BRAINSTORM_TOOL,
  get description() {
    return supervisorBrainstormSpec().description;
  },
  get parameters() {
    return supervisorBrainstormSpec().parameters as unknown as Schema;
  },
  async execute(params, { sessionId }) {
    const mark = brainstormSession(sessionId);
    if (mark === null) return { text: `${BRAINSTORM_TOOL}: this session opened no brainstorm: call ${FACTORY_TOOL_NAME} brainstorm.open first`, isError: true };
    const tool = supervisorBrainstormTool(await openBrainstorm(mark.repo, sessionId), sessionId);
    const answer = await tool.execute(sessionId, params);
    return { text: answer.content.map((part) => part.text).join("\n"), isError: answer.isError === true };
  },
};

/** A tool whose throw is an `isError` result naming it. */
function guarded(tool: AgentTool): AgentTool {
  // Over a prototype, not a spread: a spread would run the lazy schema getters at import.
  const wrapped: AgentTool = Object.create(tool);
  wrapped.execute = async (params, call) => {
    try {
      return await tool.execute(params, call);
    } catch (error) {
      return { text: `${tool.name}: ${errorText(error)}`, isError: true };
    }
  };
  return wrapped;
}

/** `tool` with the thread supervisor's brainstorm digest at the head of its answer. */
function withBrainstormDigest(tool: AgentTool): AgentTool {
  const wrapped: AgentTool = Object.create(tool);
  wrapped.execute = async (params, call) => {
    const digest = await threadSupervisorDigest(call.sessionId);
    const answer = await tool.execute(params, call);
    if (digest === null) return answer;
    await digest.tell();
    return { ...answer, text: `${digest.text}\n\n${answer.text}` };
  };
  return wrapped;
}

export const AGENT_TOOLS: readonly AgentTool[] = [
  mapTool("map_read", MAP_TOOL_SPECS.map_read, mapReadContext),
  mapTool("map_write", MAP_TOOL_SPECS.map_write, mapWriteContext),
  GIT_TOOL,
  THREAD_FACTORY_TOOL,
  REPORT_FINDING,
  SPAWN_SUBAGENT_TOOL,
  CONTRACT_WRITE_TOOL,
  READ_DIFF_TOOL,
  APP_TOOL,
  BROWSER_TOOL,
  notifySupervisorTool(reviewerIds),
  ...HAND_OVER_TOOLS,
].map(guarded);

export const SUPERVISOR_AGENT_TOOLS: readonly AgentTool[] = [SUPERVISOR_FACTORY_TOOL, SUPERVISOR_BRAINSTORM_TOOL].map(withBrainstormDigest).map(guarded);

/** Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none. */
export function isToolOfRole(role: string, tool: string): boolean {
  if (role !== "supervisor" && !Object.hasOwn(ROLES, role)) return false;
  const { factoryTools, otherTools } = roleTools(role as ToolRole);
  return factoryTools.includes(tool) || (Array.isArray(otherTools) && otherTools.includes(tool));
}
