/**
 * The agents a thread can be (contract agent-definition): genai-host's one agent registry, the machine's one library of
 * installed items (contract agent-library) and the reading of the `agent` a request names (contract fact
 * genai-host-agent-routes). A further source of agents, layer kind or model alias is added in `createThreadAgents`.
 *
 * - Consumes: harness-bridge's registry, its source of the owner's agent files, its library and `piAgentHarness`, whose
 *   global instructions file follows `PI_CODING_AGENT_DIR` of this process; the model aliases of `modelAliases.ts`; the
 *   layer kind `connectors` (contract connectors), which `server.ts` makes together with the connectors' login kind;
 *   the preview model pin, `GIGACHAD_OWN_THREADS_FILE` and the tool state folder, which place a preview's library
 * - Provides: `library`, also for the store's routes (`../library.ts`); `createThreadAgents` and `requestedAgent` for the engine bridge (`index.ts`); `recordedAgent` for the
 *   turn-start refresh (`threadSetup.ts`). `roleDefinition.ts` resolves a thread's place with the agent they answer
 *
 * Invariants:
 * - The ref holds the id and version alone: it enters the config version, which a stored name must not change
 * - A preview never opens the owner's library: what is tried in its store stays its own. A review preview shows itself
 *   by its pinned model, a workspace's live preview, which pins none, by its own-threads file
 */
import { join } from "node:path";
import {
  createAgentRegistry,
  EngineError,
  openLibrary,
  ownAgentSource,
  PlaceError,
  type AgentId,
  type AgentRef,
  type AgentRegistry,
  type AgentRegistryOptions,
  type AgentSource,
  type Engine,
  type LayerKind,
} from "harness-bridge";
import { piAgentHarness } from "harness-bridge/pi";
import { PREVIEW_MODEL } from "../gateway/previewModel.ts";
import { isRecord } from "../json.ts";
import { toolsStateDir } from "../tools/process.ts";
import { createModelOf } from "./modelAliases.ts";

/** Where a preview's genai-host keeps its own library; undefined: the machine's. */
export function libraryDirectory(
  previewModel: string | undefined,
  ownThreadsFile: string | undefined,
  stateDirectory: string,
): string | undefined {
  const isPreview = previewModel !== undefined || Boolean(ownThreadsFile);
  return isPreview ? join(stateDirectory, "library") : undefined;
}

/** The agents, skills and connectors installed on this machine, or in this preview; nothing is read until asked. */
export const library = openLibrary({
  directory: libraryDirectory(PREVIEW_MODEL, process.env.GIGACHAD_OWN_THREADS_FILE, toolsStateDir),
});

/** The agent of a thread as the backend stores it; `name` as it was at the thread's start. */
export type ThreadAgent = { id: string; version: string | null; name: string };

export type ThreadAgentsOptions = Required<Pick<AgentRegistryOptions, "serverTools">> & {
  /** The owner's agent files, prompt files and skills; default: harness-bridge's folders. */
  agentsDirectory?: string;
  promptsDirectory?: string;
  skillLibrary?: string;
  /** The installed agents and their skills; default: the machine's library. */
  installed?: AgentSource;
  /** Gives agents the connectors they name; without it a named connector has no effect. */
  connectorLayer?: LayerKind;
  /** The engine whose harnesses list the models an agent can name. */
  engine: () => Promise<Engine>;
};

export function createThreadAgents(options: ThreadAgentsOptions): AgentRegistry {
  const { agentsDirectory, promptsDirectory, skillLibrary, installed = library, connectorLayer, serverTools, engine } = options;
  return createAgentRegistry({
    modelOf: createModelOf(engine),
    sources: [ownAgentSource({ directory: agentsDirectory, skillLibrary }), installed],
    harnesses: [piAgentHarness],
    kinds: connectorLayer ? [connectorLayer] : [],
    serverTools,
    promptsDirectory,
  });
}

/** The ref a request's `agent` stands for, the current one when it names no version; undefined without an agent. */
export async function requestedAgent(value: unknown, registry: AgentRegistry): Promise<AgentRef | undefined> {
  if (value === undefined || value === null) return undefined;
  if (!isAgentInput(value)) throw new EngineError("invalid_input", "agent must be null or {id: string, version?: string | null}");
  const id = value.id as AgentId;
  if (typeof value.version === "string") return { id, version: value.version };
  const current = await currentAgent(id, registry);
  if (current === null) throw new EngineError("not_found", `there is no agent ${id}`);
  return current;
}

/** The ref of a thread's stored agent, never a newer one; undefined without an agent. */
export function recordedAgent(agent: ThreadAgent | null | undefined): AgentRef | undefined {
  if (!agent) return undefined;
  return { id: agent.id as AgentId, version: agent.version };
}

async function currentAgent(id: AgentId, registry: AgentRegistry): Promise<AgentRef | null> {
  try {
    return await registry.current(id);
  } catch (error) {
    if (error instanceof PlaceError) throw new EngineError("invalid_input", error.message);
    throw error;
  }
}

function isAgentInput(value: unknown): value is { id: string; version?: string | null } {
  if (!isRecord(value) || typeof value.id !== "string") return false;
  return value.version === undefined || value.version === null || typeof value.version === "string";
}
