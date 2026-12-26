// Public types of contract `agent-definition`: an agent's data, where agents come from, the kinds of layer an agent may
// hold, what a harness adapter tells them, and the registry that resolves an agent for a thread.
// An agent is who a thread is (name, description, prompt, optional layers); how it runs stays in the base role.
// Holds shapes only; exported whole from the package entry. Nothing here names a harness.
// Works with `places/types.ts`: a layer kind answers `ThreadDeviations`, and `resolvePlace` takes an `AgentRegistry`.
import type { BuiltinTool, HarnessId, Json, ModelId, ThinkingLevel } from "../contract";
import type { ThreadDeviations } from "../places/types";

/** Opaque: `<source id>:<name in that source>`, e.g. `own:reviewer`. Compare with === only; only the registry splits it. */
export type AgentId = string & { readonly __agentId: unique symbol };

/** `version`: null for an agent read live (the owner's files); else fixed, and the same ref always reads the same agent. */
export type AgentRef = { id: AgentId; version: string | null };

export type GeneralAgent = {
  /** Not empty, shown to people. */
  name: string;
  /** Not empty. */
  description: string;
  /** The agent's own text; empty only when `layers.prompts` names at least one prompt. */
  prompt: string;
  layers: AgentLayers;
};

/** All optional; an absent layer means: what the base has. `[]` is a value, not absence. */
export type AgentLayers = {
  /** `alias`: an outside name such as `sonnet`. */
  model?: { id: ModelId } | { alias: string };
  thinking?: ThinkingLevel;
  /** Names of the owner's prompt files. */
  prompts?: string[];
  /**
   * Exactly the built-in and tool server tools the agent has, by name, and `<connector>/<tool>` for single tools of a
   * connector. A connector without such an entry brings all its tools. Does not govern tools of harness extras.
   */
  tools?: string[];
  /** Exactly the skills the agent has. */
  skills?: LayerRef[];
  connectors?: LayerRef[];
  /** Kinds added later, and kinds nobody here knows: kept as read. */
  [kind: string]: Json | undefined;
};

/** Something named by a layer. */
export type LayerRef = {
  name: string;
  /**
   * Absent: whatever is current, of the first source that has the name. Given: exactly that library version, which a
   * source without versions (the owner's) does not have. Installed agents always give it for library items.
   */
  version?: string;
};

/** What a person must know about an agent. `text` is one sentence, ready to show, without secrets. */
export type AgentIssue =
  /** A named skill, connector or model alias is not available: the agent runs without it. */
  | { kind: "missing"; layer: string; name: string; text: string }
  /** `login`: a LoginId of contract `sign-in`. */
  | { kind: "sign_in"; login: string; text: string }
  /** A field that has no effect here; information only. */
  | { kind: "unapplied"; field: string; text: string };

/**
 * Where agents and named skills come from. Called anew for every resolution (it caches for itself if it must) and
 * never sees the base role or another layer's value.
 */
export type AgentSource = {
  /** `[a-z]+`, e.g. `own`, `library`. */
  id: string;
  /** `origin`: where an installed agent came from, ready to show; null for the owner's own. */
  listAgents(): Promise<{ ref: AgentRef; agent: GeneralAgent; origin: string | null; issues: AgentIssue[] }[]>;
  /** null: unknown. A fixed version stays readable after an update or a removal. */
  readAgent(ref: AgentRef): Promise<{ agent: GeneralAgent; issues: AgentIssue[] } | null>;
  /** `path`: absolute folder holding SKILL.md, not changed while the version exists. */
  findSkill(ref: LayerRef): Promise<{ name: string; path: string } | null>;
};

/**
 * One kind of layer: how its value is checked and what it adds to a thread. Called anew for every resolution and
 * never sees the base role or another layer's value.
 */
export type LayerKind<Value extends Json = Json> = {
  kind: string;
  /** Pure. Every problem goes into `problems`, each naming the field; the answer counts only when none was added. */
  parse(value: Json, problems: string[]): Value;
  /** Read-only, no network, fast: it also runs to list agents. `layer` is merged above the base like thread deviations. */
  apply(
    value: Value,
    context: { ref: AgentRef; harness: HarnessId; sources: readonly AgentSource[] },
  ): Promise<{ layer: ThreadDeviations; issues: AgentIssue[] }>;
};

/** What a harness adapter tells the layers about its harness. */
export type AgentHarness = {
  id: HarnessId;
  /** The built-in tools the harness really has. */
  builtinTools: readonly BuiltinTool[];
  /** Absolute paths of the person's global instructions for this harness: an agent that names prompts goes without them. */
  globalInstructionFiles(): string[];
};

export type AgentRegistryOptions = {
  /** In lookup order: the first that has a named skill wins. */
  sources: readonly AgentSource[];
  /**
   * At least one; `list` works out issues for the first. A harness not in it has no known built-in tools and no global
   * instructions.
   */
  harnesses: readonly AgentHarness[];
  /** Added to the built-in kinds model, thinking, prompts, tools and skills; a repeated kind throws. */
  kinds?: readonly LayerKind[];
  modelOf?: (alias: string) => Promise<ModelId | undefined>;
  /** Every tool of the tool servers a tool list governs, asked anew each time; default none. */
  serverTools?: () => { [server: string]: readonly string[] };
  /** Default `~/.os/chezmoi/dot_agents/prompts`. */
  promptsDirectory?: string;
};

export type AgentRegistry = {
  /**
   * All agents of all sources, in source order, then by name; issues of source and layers together. A broken file,
   * agent or source is logged and left out, the others stay.
   */
  list(): Promise<
    { ref: AgentRef; name: string; description: string; source: string; origin: string | null; issues: AgentIssue[] }[]
  >;
  /** The ref to start `id` with now (an installed agent: its current version); null when unknown. */
  current(id: AgentId): Promise<AgentRef | null>;
  /**
   * For `resolvePlace` and for naming a thread's agent. `layers`: the agent's prompt as `systemPrompt` and what each of
   * its kinds adds, all of the one place `agent`. Rejects with `PlaceError`, its `path` the agent's id: `not_found` for
   * an unknown ref, `invalid` for an invalid agent or a missing prompt. A missing skill, connector or alias is an issue.
   */
  resolve(
    ref: AgentRef,
    harness: HarnessId,
  ): Promise<{ agent: GeneralAgent; layers: ThreadDeviations[]; issues: AgentIssue[] }>;
};
