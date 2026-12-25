/**
 * What a factory agent run as an engine thread starts with (contract factory-thread-agents): what its Pi process gets, in a
 * thread's terms. `role-child.ts` and `thread-task.ts` pass it as `runRole`'s `adaptAgent`, so a running thread keeps it.
 * - The system prompt is the launcher's composed one, whole: the first message holds the task or prompt only
 * - Resources are the agent configuration's (`agentConfig`): its extensions, without the factory's own, whose work the
 *   tool server and the run hooks do. Of the `builtin:` ones only codemode has a switch; the others are left out
 * - A reading role's thread runs Pi's own `bash`, behind the guard its Pi process has: `pi/thread-shell.ts` is its first
 *   extension, so no configured one rewrites a command before it is judged
 * - A thread has an agent dir of its own, so the extensions' settings files of the user's are copied into it. Copies:
 *   pi-context-prune refuses a link
 * - The user's `factory` folder is linked into that dir, since its state is live and shared: Pi hands the dir on to the
 *   agent's shell, where `factoryHome` finds the machine's cores, settings and tasks through the link
 * - The visible tools are `visibleTools`' of the role, the tool server's under their thread names. A tool that only
 *   submits an answer is on no server, so it stays out: a thread hands off by its output schema
 * - Trap: an `only` limit switches on every built-in it names, so a server tool is named by its thread name alone
 * - Every role's thread ranges an unranged `read` as its Pi does (`rangedReadDecision`, a `beforeTool` decision). The
 *   hook gates the thread for good: each process that sends it a turn attaches one first
 * - The one module of the factory that names a harness's own settings
 */
import { join } from "node:path";
import { copiedAgentDirFiles, type AgentDefinition, type Json, type PiExtras, type Role, type ToolCallRequest, type ToolDecision } from "harness-bridge";
import { agentConfig, factoryExtensions } from "../base/settings.ts";
import { rangedReadInput } from "../base/util.ts";
import { PRUNING_TOOLS, ROLES, visibleTools, type AgentRole } from "./agent-roles.ts";
import { TOOL_SERVER_NAME } from "./tool-server.ts";

const BUILTIN_PREFIX = "builtin:";
const CODEMODE_EXTENSION = `${BUILTIN_PREFIX}codemode`;
/** Below the user's Pi agent dir: pi-context-prune's, pi-rtk-optimizer's and pi-hashline's settings; a missing one is skipped. */
const EXTENSION_SETTINGS = ["context-prune", "extensions/pi-rtk-optimizer", "hashline.json"];
const FACTORY_HOME_ENTRY = "factory";
// `import.meta.dirname`, not Bun's `import.meta.dir`: inside Pi the latter is no path.
const THREAD_SHELL_EXTENSION = join(import.meta.dirname, "..", "pi", "thread-shell.ts");

/** Allows a call, an unranged `read` ranged from the file start. */
export function rangedReadDecision(call: ToolCallRequest): ToolDecision {
  const ranged = rangedReadInput(call.name, call.input);
  return ranged === null ? { allow: true } : { allow: true, input: ranged as Json };
}

/** Makes the definition of a thread of `roleFile` that of the factory's `role` with `systemPrompt`. */
export async function threadAgent(role: AgentRole, systemPrompt: string, roleFile: Role): Promise<(agent: AgentDefinition) => AgentDefinition> {
  const serverTools = roleFile.serverTools[TOOL_SERVER_NAME] ?? [];
  const extras = await piExtras(hasReadOnlyShell(role) ? [THREAD_SHELL_EXTENSION] : []);
  return (agent) => ({ ...agent, systemPrompt, extras, toolLimit: toolLimit(role, serverTools) });
}

/** Whether the role never writes and still has a shell; a role that edits files takes every loaded tool. */
function hasReadOnlyShell(role: AgentRole): boolean {
  const { otherTools } = ROLES[role].tools;
  return otherTools !== "every-loaded" && otherTools.includes("bash");
}

async function piExtras(guards: readonly string[]): Promise<PiExtras> {
  // The factory's own entry comes first.
  const configured = factoryExtensions().slice(1);
  return {
    extensions: [...guards, ...configured.filter((source) => !source.startsWith(BUILTIN_PREFIX))],
    codemode: configured.includes(CODEMODE_EXTENSION),
    agentDirEntries: [FACTORY_HOME_ENTRY],
    agentDirFiles: await copiedAgentDirFiles({ agentDirCopies: EXTENSION_SETTINGS }),
  };
}

function toolLimit(role: AgentRole, serverTools: readonly string[]): AgentDefinition["toolLimit"] {
  const { factoryTools, otherTools } = ROLES[role].tools;
  const { readingTools, hiddenTools } = agentConfig();
  if (otherTools === "every-loaded") return { except: [...hiddenTools, ...PRUNING_TOOLS] };
  const threadName = (tool: string) => (serverTools.includes(tool) ? `mcp__${TOOL_SERVER_NAME}__${tool}` : tool);
  return { only: visibleTools(role, [...factoryTools, ...otherTools, ...readingTools]).map(threadName) };
}
