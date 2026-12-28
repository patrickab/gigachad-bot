/**
 * The agents a thread can be: their registry, the library of installed items and the reading of the `agent` a request
 * names. A preview opens a library of its own, never the owner's.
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
import { isRecord } from "../json.ts";
import { toolsStateDir } from "../tools/process.ts";
import { createModelOf } from "./modelAliases.ts";

// The backend sets it, possibly to an empty string, for every process of a preview.
const PREVIEW_MARKER_VARIABLE = "FACTORY_SANDBOX_ENV";

/** The folder of a preview's own library; undefined outside a preview, which means the machine's library. */
export function libraryDirectory(environment: NodeJS.ProcessEnv, stateDirectory: string): string | undefined {
  const isPreview = environment[PREVIEW_MARKER_VARIABLE] !== undefined;
  return isPreview ? join(stateDirectory, "library") : undefined;
}

/** The agents, skills and connectors installed on this machine, or in this preview. */
export const library = openLibrary({ directory: libraryDirectory(process.env, toolsStateDir) });

/** The agent of a thread as the backend stores it; `name` as it was at the thread's start. */
export type ThreadAgent = { id: string; version: string | null; name: string };

export type ThreadAgentsOptions = Required<Pick<AgentRegistryOptions, "serverTools">> & {
  agentsDirectory?: string;
  promptsDirectory?: string;
  skillLibrary?: string;
  installed?: AgentSource;
  /** Gives agents the connectors they name; without it a named connector has no effect. */
  connectorLayer?: LayerKind;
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
  // Without the name: the ref enters the config version, which a renamed agent must not change.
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
