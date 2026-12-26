// The built-in kinds of agent layer (contract `agent-definition`): model, thinking, prompts, tools and skills, and
// `checkAgent`, the one check of an agent's fields and layers. Internal: `registry.ts` and `ownAgentSource.ts` use it.
// - A kind never sees the base: it replaces what the base has by hiding `"*"` and lists its own values in the same layer
// - Entries `<connector>/<tool>` become `mcpTools`; whether the thread has that connector is known only to the merge
// - A missing prompt rejects; a missing skill, a missing alias and a tool nothing provides are issues
// Works with `types.ts` (shapes), `../places/types.ts` (`ThreadDeviations`, `PlaceError`) and
// `../places/layerFile.ts` (the thinking levels).
import { stat } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { isSameConnectorName } from "../connectors/connector";
import type { BuiltinTool, HarnessId, Json, ModelId, ThinkingLevel } from "../contract";
import { isThinkingLevel, THINKING_LEVELS } from "../places/layerFile";
import { PlaceError } from "../places/types";
import { isFilledString, isPlainObject } from "../values";
import type {
  AgentHarness,
  AgentId,
  AgentIssue,
  AgentLayers,
  AgentRegistryOptions,
  AgentSource,
  GeneralAgent,
  LayerKind,
  LayerRef,
} from "./types";

const DEFAULT_PROMPTS_DIRECTORY = join(homedir(), ".os/chezmoi/dot_agents/prompts");
const EVERYTHING = "*";

type ModelLayer = NonNullable<AgentLayers["model"]>;
type KindOptions = Pick<AgentRegistryOptions, "harnesses" | "modelOf" | "serverTools" | "promptsDirectory">;
type ToolServers = { [server: string]: readonly string[] };
type SortedTools = {
  tools: BuiltinTool[];
  serverTools: { [server: string]: string[] };
  mcpTools: { [connector: string]: string[] };
  unknown: string[];
};

/** A layer of an agent with the kind that knows it, its value as that kind parsed it. */
export type ParsedLayer = { kind: LayerKind; value: Json };

export function builtinLayerKinds(options: KindOptions): LayerKind[] {
  const harnessOf = (id: HarnessId) => options.harnesses.find((harness) => harness.id === id);
  return [
    modelKind(options.modelOf),
    thinkingKind,
    promptsKind(options.promptsDirectory ?? DEFAULT_PROMPTS_DIRECTORY, harnessOf),
    toolsKind(options.serverTools ?? (() => ({})), harnessOf),
    skillsKind,
  ];
}

/** Every problem of the agent, each naming its field, and its layers of `kinds` in the order of `kinds`. */
export function checkAgent(
  agent: GeneralAgent,
  kinds: readonly LayerKind[],
): { problems: string[]; layers: ParsedLayer[] } {
  const problems: string[] = [];
  const { name, description, prompt, layers } = agent;
  if (!isFilledString(name)) problems.push("name: required, must be a non-empty string");
  if (!isFilledString(description)) problems.push("description: required, must be a non-empty string");
  const hasNamedPrompts = Array.isArray(layers.prompts) && layers.prompts.length > 0;
  if (!isFilledString(prompt) && !hasNamedPrompts) {
    problems.push("prompt: must not be empty for an agent that names no prompts");
  }

  const parsedLayers: ParsedLayer[] = [];
  for (const kind of kinds) {
    const value = layers[kind.kind];
    if (value !== undefined) parsedLayers.push({ kind, value: kind.parse(value, problems) });
  }
  return { problems, layers: parsedLayers };
}

function modelKind(modelOf: AgentRegistryOptions["modelOf"]): LayerKind<ModelLayer> {
  return {
    kind: "model",
    parse(value, problems) {
      const isModel = isPlainObject(value) && (isFilledString(value.id) || isFilledString(value.alias));
      if (!isModel) problems.push("model: must be a model id or an alias");
      return value as ModelLayer;
    },
    async apply(model) {
      if ("id" in model) return { layer: { model: model.id }, issues: [] };
      const id = await modelOf?.(model.alias);
      if (id !== undefined) return { layer: { model: id }, issues: [] };
      const text = `The model "${model.alias}" is not available, so the default model is used.`;
      return { layer: {}, issues: [{ kind: "missing", layer: "model", name: model.alias, text }] };
    },
  };
}

const thinkingKind: LayerKind<ThinkingLevel> = {
  kind: "thinking",
  parse(value, problems) {
    if (!isThinkingLevel(value)) problems.push(`thinking: must be one of ${Object.keys(THINKING_LEVELS).join(", ")}`);
    return value as ThinkingLevel;
  },
  async apply(thinking) {
    return { layer: { thinking }, issues: [] };
  },
};

function promptsKind(
  directory: string,
  harnessOf: (id: HarnessId) => AgentHarness | undefined,
): LayerKind<string[]> {
  return {
    kind: "prompts",
    parse(value, problems) {
      const names = parseNames("prompts", value, problems);
      const outside = names.filter((name) => basename(name) !== name);
      problems.push(...outside.map((name) => `prompts: "${name}" must be the name of a prompt file, not a path`));
      return names;
    },
    async apply(names, { ref, harness }) {
      if (names.length === 0) return { layer: {}, issues: [] };
      const contextFiles = await existingPromptFiles(directory, names, ref.id);
      const replacedFiles = harnessOf(harness)?.globalInstructionFiles() ?? [];
      return { layer: { contextFiles, hide: { contextFiles: replacedFiles } }, issues: [] };
    },
  };
}

function toolsKind(
  serverToolsNow: () => ToolServers,
  harnessOf: (id: HarnessId) => AgentHarness | undefined,
): LayerKind<string[]> {
  return {
    kind: "tools",
    parse: (value, problems) => parseNames("tools", value, problems),
    async apply(names, { harness }) {
      const servers = serverToolsNow();
      const { unknown, ...listed } = sortTools(names, harnessOf(harness)?.builtinTools ?? [], servers);
      const hiddenServerTools = Object.fromEntries(Object.keys(servers).map((server) => [server, [EVERYTHING]]));
      const issues = unknown.map((name): AgentIssue => {
        return { kind: "unapplied", field: "tools", text: `The tool "${name}" does not exist here and is left out.` };
      });
      return { layer: { ...listed, hide: { tools: [EVERYTHING], serverTools: hiddenServerTools } }, issues };
    },
  };
}

const skillsKind: LayerKind<LayerRef[]> = {
  kind: "skills",
  parse(value, problems) {
    const isRefList = Array.isArray(value) && value.every(isLayerRef);
    if (isRefList) return value as LayerRef[];
    problems.push("skills: must be a list of skill names");
    return [];
  },
  async apply(refs, { sources }) {
    const paths: string[] = [];
    const issues: AgentIssue[] = [];
    for (const ref of refs) {
      const skill = await findSkill(ref, sources);
      if (skill !== null) {
        paths.push(skill.path);
        continue;
      }
      const text = `The skill "${ref.name}" is not available, so the agent runs without it.`;
      issues.push({ kind: "missing", layer: "skills", name: ref.name, text });
    }
    return { layer: { skills: [...new Set(paths)], hide: { skills: [EVERYTHING] } }, issues };
  },
};

/** Say of each name who provides it; a built-in tool the harness has goes before a server's tool of the same name. */
function sortTools(names: string[], builtinTools: readonly BuiltinTool[], servers: ToolServers): SortedTools {
  const tools: BuiltinTool[] = [];
  const serverTools = new Map<string, string[]>();
  const mcpTools = new Map<string, string[]>();
  const unknown: string[] = [];

  for (const name of new Set(names)) {
    const builtinTool = builtinTools.find((tool) => tool === name);
    const server = Object.keys(servers).find((candidate) => servers[candidate]!.includes(name));
    const [, connector, connectorTool] = /^([^/]+)\/(.+)$/.exec(name) ?? [];
    if (builtinTool !== undefined) tools.push(builtinTool);
    else if (server !== undefined) addTo(serverTools, server, name);
    else if (connector !== undefined && connectorTool !== undefined) {
      const earlierSpelling = [...mcpTools.keys()].find((named) => isSameConnectorName(named, connector));
      addTo(mcpTools, earlierSpelling ?? connector, connectorTool);
    }
    else unknown.push(name);
  }
  return {
    tools,
    serverTools: Object.fromEntries(serverTools),
    mcpTools: Object.fromEntries(mcpTools),
    unknown,
  };
}

function addTo(lists: Map<string, string[]>, key: string, item: string): void {
  lists.set(key, [...(lists.get(key) ?? []), item]);
}

/** The paths of the named prompts, in order; `PlaceError` `invalid` naming every one that does not exist. */
async function existingPromptFiles(directory: string, names: string[], agent: AgentId): Promise<string[]> {
  const paths = names.map((name) => join(directory, `${name}.md`));
  const isFile = await Promise.all(paths.map((path) => stat(path).then((entry) => entry.isFile(), () => false)));
  const missing = names.filter((_, index) => !isFile[index]);
  if (missing.length > 0) {
    throw new PlaceError("invalid", agent, missing.map((name) => `prompts: "${name}" does not exist in ${directory}`));
  }
  return paths;
}

async function findSkill(ref: LayerRef, sources: readonly AgentSource[]): Promise<{ path: string } | null> {
  for (const source of sources) {
    const skill = await source.findSkill(ref);
    if (skill !== null) return skill;
  }
  return null;
}

function parseNames(field: string, value: Json, problems: string[]): string[] {
  const isNameList = Array.isArray(value) && value.every(isFilledString);
  if (isNameList) return value as string[];
  problems.push(`${field}: must be a list of names`);
  return [];
}

function isLayerRef(value: Json): boolean {
  if (!isPlainObject(value)) return false;
  return isFilledString(value.name) && (value.version === undefined || isFilledString(value.version));
}
