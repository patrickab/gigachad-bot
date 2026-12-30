/**
 * The one home of every role's initial context: the ordered parts of its system prompt and of its first message.
 * - A launcher gathers inputs (data, or a section body rendered from data) and calls `compose`; the order of the parts
 *   and their headings live in the role table (`ROLES`, `agent-roles.ts`)
 * - The role's configured fragment files (`agentConfig().prompts`, `fastPrompts` for the fast lane) lead its system
 *   prompt; a missing file or a key naming no role fails the compose, never an empty part
 * - The prompt of the role's definition (`agent-definitions.ts`) follows them; the fast lane has a whole prompt of its own
 *   and reads no definition
 * - The map inputs come from `context-map.ts`
 * - `storyFormat`: the user's format for texts to them, which whoever asks an agent for one puts into the question
 * - `factParts`: each part's `ContextPartKind` for the run facts (contract run-facts), by its name and stability
 * - Imports only `node:`, plain modules, `settings.ts` and packages: the scout runner and the coder's Pi load it
 */
import { existsSync, readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import * as prompts from "./prompts.ts";
import { agentDefinition, agentDefinitionPath } from "./agent-definitions.ts";
import { AGENT_ROLES, ROLES, type AgentRole, type ContextRole, type RoleRow } from "./agent-roles.ts";
import { contextPart, type ContextPartRecord } from "./agent-contexts.ts";
import { agentConfig, agentConfigPath } from "../base/settings.ts";
import type { Settings } from "../answers.ts";
import type { ContextPartKind } from "../answers.ts";
import type { PromptPart } from "../base/run-facts.ts";
import { ifMissing } from "../base/util.ts";

/** The text of `~/.agents/prompts/story-format.md`, null when the file is missing. */
export function storyFormat(): Promise<string | null> {
  return ifMissing(readFile(join(homedir(), ".agents", "prompts", "story-format.md"), "utf8"), null);
}

/** The named inputs a launcher supplies. */
export type ContextInput =
  | "rolePrompt"
  | "contracts"
  | "request"
  | "header"
  | "planDocument"
  | "ownContracts"
  | "goal"
  | "specifications"
  | "why"
  | "goalBefore"
  | "tasks"
  | "running"
  | "scouts"
  | "instruction"
  | "planContracts"
  | "openGraph"
  | "surroundings"
  | "followUps"
  | "handoff"
  | "gates"
  | "flaky"
  | "mapIndex"
  | "mapViews"
  | "writerInstructions"
  | "paths"
  | "concern"
  | "questions"
  | "budget"
  | "diff";

/** `neededTool`: the factory tool the part is about; the part is left out of a launch that withholds it. */
export type ContextPart =
  | string
  | { text: string; neededTool: string }
  | { file: readonly string[]; heading?: string }
  | { input: ContextInput; heading?: string; neededTool?: string };

/** `withheldTools`: the factory tools of the role's row this launch is not offered. */
export type ContextInputs = { root: string; lane?: Settings["lane"]; withheldTools?: readonly string[] } & Partial<Record<ContextInput, string>>;

const withHeading = (heading: string | undefined, body: string): string => (heading === undefined ? body : `${heading}\n\n${body}`);

const PROMPTS_SOURCE = "src/agents/prompts.ts";

/** The export name of the fragment `text` in src/agents/prompts.ts. */
function fragmentName(text: string): string {
  const entry = Object.entries(prompts).find(([, value]) => value === text);
  if (entry === undefined) throw new Error(`Context fragment is no string export of ${PROMPTS_SOURCE}: ${text.slice(0, 60)}`);
  return entry[0];
}

/** A part's record, null when omitted. */
function renderPart(part: ContextPart, inputs: ContextInputs, stable: boolean): ContextPartRecord | null {
  if (typeof part === "string") return part === "" ? null : contextPart(fragmentName(part), PROMPTS_SOURCE, stable, part);
  const neededTool = "neededTool" in part ? part.neededTool : undefined;
  const isToolWithheld = neededTool !== undefined && inputs.withheldTools?.includes(neededTool);
  if (isToolWithheld) return null;
  if ("text" in part) return renderPart(part.text, inputs, stable);
  if ("input" in part) {
    const value = inputs[part.input] ?? "";
    if (value === "") return null;
    const text = withHeading(part.heading, value);
    return contextPart(part.input, "input", stable, text);
  }
  const path = part.file.map((name) => join(inputs.root, name)).find((candidate) => existsSync(candidate));
  if (path === undefined) return null;
  const heading = part.heading?.replace("{file}", basename(path));
  return contextPart(basename(path), path, stable, withHeading(heading, readFileSync(path, "utf8").trim()));
}

function renderParts(parts: readonly ContextPart[], inputs: ContextInputs, stable: boolean): ContextPartRecord[] {
  const records = parts.map((part) => renderPart(part, inputs, stable));
  return records.filter((record) => record !== null && record.text !== "") as ContextPartRecord[];
}

const joinTexts = (parts: readonly ContextPartRecord[]): string => parts.map((part) => part.text).join("\n\n");

/** Throws when a key of the configured `fragments` names none of `roles`. */
function checkFragmentRoles(fragments: Record<string, string[]>, roles: readonly string[], key: string): void {
  const unknownRole = Object.keys(fragments).find((name) => !roles.includes(name));
  if (unknownRole !== undefined) throw new Error(`${agentConfigPath()}: ${key}.${unknownRole} names no role; the roles are ${roles.join(", ")}`);
}

/** The fragment files configured for `rowRole`'s system prompt in its lane. */
function configuredFragments(rowRole: AgentRole, isFastLane: boolean): string[] {
  const { prompts: systemFragments, fastPrompts: fastFragments } = agentConfig();
  const fastRoles = AGENT_ROLES.filter((each) => (ROLES[each] as RoleRow).fastSystem !== undefined);
  checkFragmentRoles(systemFragments, AGENT_ROLES, "prompts");
  checkFragmentRoles(fastFragments, fastRoles, "fastPrompts");
  return (isFastLane ? fastFragments : systemFragments)[rowRole] ?? [];
}

function fragmentPart(path: string, rowRole: AgentRole): ContextPartRecord {
  if (!existsSync(path)) throw new Error(`The prompt fragment ${path} configured for ${rowRole} (${agentConfigPath()}) does not exist`);
  return contextPart(basename(path), path, true, readFileSync(path, "utf8").trim());
}

function definitionPart(rowRole: AgentRole): ContextPartRecord {
  const path = agentDefinitionPath(rowRole);
  return contextPart(basename(path), path, true, agentDefinition(rowRole).prompt);
}

const MAP_INPUTS: readonly string[] = ["mapIndex", "mapViews"] satisfies ContextInput[];
const CONTRACT_INPUTS: readonly string[] = ["contracts", "ownContracts", "planContracts"] satisfies ContextInput[];

/** Map and contract inputs by name; else the system prompt's parts, the factory's fixed instructions of a message, the brief. */
function partKind(part: ContextPartRecord): ContextPartKind {
  const isInput = part.source === "input";
  if (isInput && MAP_INPUTS.includes(part.name)) return "map";
  if (isInput && CONTRACT_INPUTS.includes(part.name)) return "contracts";
  if (part.stable) return "systemPrompt";
  return part.source === PROMPTS_SOURCE ? "other" : "brief";
}

/** Recorded context parts as run-fact parts, each in exactly one kind. */
export function factParts(parts: readonly ContextPartRecord[]): PromptPart[] {
  return parts.map((part) => ({ name: part.name, kind: partKind(part), chars: part.text.length }));
}

/** The `role`'s system prompt and first message from `inputs`, and their parts. */
export async function compose(role: ContextRole, inputs: ContextInputs): Promise<{ system: string; first: string; parts: ContextPartRecord[] }> {
  const rowRole = AGENT_ROLES.find((each) => Object.hasOwn(ROLES[each].firstMessages, role)) as AgentRole;
  const row: RoleRow = ROLES[rowRole];
  const isFastLane = inputs.lane === "fast";
  const system = isFastLane ? row.fastSystem : row.system;
  if (system === undefined) throw new Error(`Role ${role} has no fast lane`);
  const fragmentParts = configuredFragments(rowRole, isFastLane).map((path) => fragmentPart(path, rowRole));
  const definitionParts = isFastLane ? [] : [definitionPart(rowRole)];
  const systemParts = [...fragmentParts, ...definitionParts, ...renderParts(system, inputs, true)].filter((part) => part.text !== "");
  const firstParts = renderParts(row.firstMessages[role]!, inputs, false);
  return { system: joinTexts(systemParts), first: joinTexts(firstParts), parts: [...systemParts, ...firstParts] };
}

