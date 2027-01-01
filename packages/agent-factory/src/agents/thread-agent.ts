/**
 * What a factory agent run as an engine thread starts with (contract factory-thread-agents): what its Pi process gets, in a
 * thread's terms. `thread-launch.ts` passes it as `runRole`'s `adaptAgent`, so a running thread keeps it.
 * - Its harness, model and thinking level are `threadModel`'s: the engine refuses a level the model does not list, where
 *   Pi moves it to one the model has, so the thread is started with that one
 * - The system prompt is the launcher's composed one, whole: the first message holds the task or prompt only
 * - The role's definition (`agent-definitions.ts`) gives the built-in tools; the factory tools the thread is granted are
 *   `ROLES`' (`threadServerTools`)
 * - Resources are the agent configuration's (`agentConfig`): its extensions, without the factory's own, whose work the
 *   tool server and the run hooks do. Of the `builtin:` ones only codemode has a switch; the others are left out
 * - A reading role's thread runs Pi's own `bash`; `pi/thread-shell.ts`, its first extension, gives each command the
 *   agent's values
 * - A thread has an agent dir of its own, so the extensions' settings files of the user's are copied into it. Copies:
 *   pi-context-prune refuses a link
 * - Of the user's `settings.json` it takes `USER_SETTINGS`, those that act on a headless run. Left out: the model and
 *   tools (the launch's and the role's), resources (the agent configuration's), the delivery of queued messages (the
 *   engine's), and what concerns a terminal, project trust or updates
 * - The user's `factory` folder is linked into that dir, since its state is live and shared: Pi hands the dir on to the
 *   agent's shell, where `factoryHome` finds the machine's cores, settings and tasks through the link
 * - Its Pi process, with all it starts, lies in the factory's agents slice (`extras.slice`), whose CPU weight this
 *   process holds: the thread yields a busy CPU to the user's programs as a factory agent's own Pi process does
 * - Its shell commands find no variable that reads like a secret or that nobody listed (`extras.withholdsSecrets`); its Pi
 *   process keeps them, as models and extensions read their keys there
 * - The visible tools are `visibleTools`' of the role, the tool server's under their thread names, a hand-over tool
 *   with a contract in `agent-definitions/contracts` among them
 * - Trap: an `only` limit switches on every built-in it names, so a server tool is named by its thread name alone
 * - Every role's thread ranges an unranged `read` as its Pi does (`rangedReadDecision`, a `beforeTool` decision). The
 *   hook gates the thread for good: each process that sends it a turn attaches one first
 * - The one module of the factory that names a harness's own settings
 */
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { agentRole, copiedAgentDirFiles, type AgentDefinition, type Engine, type HarnessId, type Json, type ModelId, type PiExtras, type Role, type ThinkingLevel, type ToolCallRequest, type ToolDecision } from "harness-bridge";
import type { AgentLaunch } from "../answers.ts";
import { AGENTS_SLICE } from "../base/control-group.ts";
import { agentConfig, factoryExtensions } from "../base/settings.ts";
import { holdFactoryCpuWeight } from "../base/spawn.ts";
import { rangedReadInput } from "../base/util.ts";
import { agentDefinition, agentDefinitionPath } from "./agent-definitions.ts";
import { PRUNING_TOOLS, ROLES, threadServerTools, visibleTools, type AgentRole } from "./agent-roles.ts";
import { TOOL_SERVER_NAME } from "./tool-server.ts";

/** The only harness the Pi engine serves. */
const THREAD_HARNESS = "pi-bare" as HarnessId;
const BUILTIN_PREFIX = "builtin:";
const CODEMODE_EXTENSION = `${BUILTIN_PREFIX}codemode`;
/** Below the user's Pi agent dir: pi-context-prune's, pi-rtk-optimizer's and pi-hashline's settings; a missing one is skipped. */
const EXTENSION_SETTINGS = ["context-prune", "extensions/pi-rtk-optimizer", "hashline.json"];
const USER_SETTINGS = [
  "defaultThinkingLevel",
  "modelThinkingLevels",
  "thinkingBudgets",
  "retry",
  "compaction",
  "cacheWarming",
  "transport",
  "httpProxy",
  "httpIdleTimeoutMs",
  "websocketConnectTimeoutMs",
  "images",
  "codemode",
  "shellPath",
  "shellCommandPrefix",
];
const FACTORY_HOME_ENTRY = "factory";
const LEVELS_ASCENDING: readonly ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
// `import.meta.dirname`, not Bun's `import.meta.dir`: inside Pi the latter is no path.
const THREAD_SHELL_EXTENSION = join(import.meta.dirname, "..", "pi", "thread-shell.ts");
/** Loads last: it undoes what a configured Vibe extension marks. */
const API_CREDITS_EXTENSION = fileURLToPath(import.meta.resolve("completion-bridge/api-credits-extension"));

/** Allows a call, an unranged `read` ranged from the file start. */
export function rangedReadDecision(call: ToolCallRequest): ToolDecision {
  const ranged = rangedReadInput(call.name, call.input);
  return ranged === null ? { allow: true } : { allow: true, input: ranged as Json };
}

/** The role a thread of `role` starts from: its definition with the role's server tools less `withheldTools`; throws `PlaceError` for a faulty one. */
export function loadThreadRole(role: AgentRole, withheldTools?: readonly string[]): Role {
  const tools = threadServerTools(role, withheldTools);
  // A named server is granted even without a tool: a role without one names no server
  const serverTools: Role["serverTools"] = tools.length === 0 ? {} : { [TOOL_SERVER_NAME]: tools };
  // No defaults: `startThread` gives every thread the harness and model of its launch
  return agentRole(agentDefinition(role), { path: agentDefinitionPath(role), defaults: {}, serverTools });
}

/** The harness, model and thinking level a thread of `agent` starts with. */
export async function threadModel(engine: Pick<Engine, "harnesses">, agent: AgentLaunch): Promise<{ harness: HarnessId; model: ModelId; thinking?: ThinkingLevel }> {
  const harness = THREAD_HARNESS;
  const model = agent.model as ModelId;
  if (agent.thinking === null) return { harness, model };
  const harnesses = await engine.harnesses();
  const offered = harnesses.find((candidate) => candidate.id === harness)?.models.find((candidate) => candidate.id === model);
  // A model the engine does not offer keeps the chosen level: the engine refuses it by name
  const thinking = offered === undefined ? agent.thinking : nearestLevel(agent.thinking, offered.thinkingLevels);
  return thinking === undefined ? { harness, model } : { harness, model, thinking };
}

/** Pi's rule (`clampThinkingLevel` of pi-ai): `chosen` where offered, else the next higher offered one, else the next lower. */
function nearestLevel(chosen: ThinkingLevel, offered: readonly ThinkingLevel[]): ThinkingLevel | undefined {
  const rank = LEVELS_ASCENDING.indexOf(chosen);
  const atLeastChosen = LEVELS_ASCENDING.slice(rank);
  const belowChosen = LEVELS_ASCENDING.slice(0, rank).reverse();
  return [...atLeastChosen, ...belowChosen].find((level) => offered.includes(level));
}

/** Makes a thread's definition that of the factory's `role` with `systemPrompt` and the granted `serverTools`. */
export async function threadAgent(role: AgentRole, systemPrompt: string, serverTools: readonly string[] = threadServerTools(role)): Promise<(agent: AgentDefinition) => AgentDefinition> {
  const extras = await piExtras(hasReadOnlyShell(role) ? [THREAD_SHELL_EXTENSION] : []);
  holdFactoryCpuWeight();
  return (agent) => ({ ...agent, systemPrompt, extras, toolLimit: toolLimit(role, serverTools) });
}

/** Whether the role never writes and still has a shell; a role that edits files takes every loaded tool. */
function hasReadOnlyShell(role: AgentRole): boolean {
  const { otherTools } = ROLES[role].tools;
  return otherTools !== "every-loaded" && otherTools.includes("bash");
}

async function piExtras(leadingExtensions: readonly string[]): Promise<PiExtras> {
  const configured = factoryExtensions();
  return {
    extensions: [...leadingExtensions, ...configured.filter((source) => !source.startsWith(BUILTIN_PREFIX)), API_CREDITS_EXTENSION],
    codemode: configured.includes(CODEMODE_EXTENSION),
    agentDirEntries: [FACTORY_HOME_ENTRY],
    agentDirFiles: await copiedAgentDirFiles({ agentDirCopies: EXTENSION_SETTINGS }),
    settingsKeys: USER_SETTINGS,
    slice: AGENTS_SLICE,
    withholdsSecrets: true,
  };
}

function toolLimit(role: AgentRole, serverTools: readonly string[]): AgentDefinition["toolLimit"] {
  const { otherTools } = ROLES[role].tools;
  const { readingTools, hiddenTools } = agentConfig();
  if (otherTools === "every-loaded") return { except: [...hiddenTools, ...PRUNING_TOOLS] };
  const threadName = (tool: string) => (serverTools.includes(tool) ? `mcp__${TOOL_SERVER_NAME}__${tool}` : tool);
  return { only: visibleTools(role, [...serverTools, ...otherTools, ...readingTools]).map(threadName) };
}
