// A session's context breakdown on the t3 fork (`contextBreakdown`, capability `contextUsage`): the used tokens split
// into the parts of its agent definition and the conversation.
// - `usedTokens` / `windowTokens` are what `contextUsage` answers; `conversation` is the remainder, floored at 0
// - Each part is estimated as ceil(characters / 4) of what the held definition holds (`ThreadDefinitions`, only the
//   definitions this connection PUT): the system prompt plus each skill's name and path, each context file's
//   labelled block, the built-in tool names, each MCP server's entry as JSON
// - Pi's context-usage extension reports its own numbers as widget record `pi.widget/context_usage` (the latest of
//   the runs not rolled back counts); each part it reports replaces the estimate (`estimated: false`). Its `system` +
//   `skills` categories are `systemPrompt`; a tool item `mcp__<server>__<tool>` belongs to the longest matching MCP
//   server name, every other tool item (the browser's reserved server too when the definition has no such server) to
//   `builtinTools`. A malformed record is ignored
// - Trap: bare Pi runs with `--no-context-files`, so a real Pi's `contextFiles` category is empty and the adapter's
//   `<project_instructions>` blocks are one `system` item named `project_instructions`. Its tokens leave
//   `systemPrompt` and are split over the definition's context files in proportion to their estimates; a non-empty
//   `contextFiles` category (the fake Pi's) is read by path instead and the item stays in `systemPrompt`
// - Without a held definition the parts come from the record alone; with neither it rejects `unsupported`
//   (`contextUsage`), as `fork` does for a session of another connection
// - Detail (contract `richer-shapes-adapter`), each field from the record where it reports it, else estimated:
//   - Rows (`builtinTools.tools`, `mcpServers[].tools`, `skills`): the record's items (an MCP tool without its
//     `mcp__<server>__` prefix); estimated rows are the definition's tools and skills, sharing out their part's
//     estimate by characters so they never sum above it; MCP tool rows only from the record. Largest first, ties by
//     name; an empty row list is absent
//   - `conversationParts`: the record's conversation categories (`summaries` + `other` as `other` when above 0),
//     each missing one estimated; estimated from the session's transcript items when the record has none of the five
//     (an injected context counts as user text: the harness gets it as a user message)
//   - `compactionReserveTokens`: only from a record whose compaction is enabled
// - The rules are pure (`breakdownOf`, `readPiContextUsage`); the fork is read only in `contextBreakdown`
// Works with `engine.ts` (delegates here), `turnControl.ts` (the capability check), `contextUsage.ts` (the usage),
// `transcript.ts` (the session's items) and `agentDefinition.ts` (the held definitions).
import type {
  BuiltinTool,
  Capability,
  ContextBreakdown,
  ContextUsage,
  HarnessId,
  Json,
  NamedTokenCount,
  SessionId,
  TokenCount,
  TranscriptItem,
} from "harness-bridge";

import type { McpToolSize } from "../tools/listTools";
import { driverKindOf, type HeldDefinition, type ThreadDefinitions } from "./agentDefinition";
import { CHARACTERS_PER_TOKEN } from "./contextEdits";
import { contextUsage } from "./contextUsage";
import { translatingWireErrors, unsupported } from "./errors";
import { mapStoredItems, storedTranscript } from "./transcript";
import { requireSessionCapability, type HarnessCapabilities } from "./turnControl";
import type { Wire } from "./wire";
import type { T3Run } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set();

/**
 * What enabling each built-in tool adds to a session's context, per driver, in tokens. The definitions live inside the
 * harness, so the adapter cannot read them: measured as the difference in used tokens between a bare session with only
 * that tool and one with none (Claude Code 2.x, claude-haiku-4-5). Pi reports its tools itself.
 */
const BUILTIN_TOOL_TOKENS_BY_DRIVER: Readonly<Partial<Record<string, Partial<Record<BuiltinTool, number>>>>> = {
  claudeAgent: {
    read: 1421,
    write: 921,
    edit: 1089,
    bash: 4080,
    grep: 1743,
    find: 910,
    web_fetch: 1247,
    web_search: 1351,
  },
};

/** Sizes the adapter knows beyond the definition's text: measured built-in tools and the MCP servers' listed tools. */
export type KnownSizes = {
  builtinToolTokens?: Partial<Record<BuiltinTool, number>>;
  /** By server name; a server missing here keeps the estimate from its definition. */
  mcpTools?: ReadonlyMap<string, McpToolSize[]>;
};

const CONTEXT_USAGE_TOOL_NAME = "pi.widget/context_usage";
const CONTEXT_USAGE_EVENT_TYPE = "context_usage";
const CONTEXT_USAGE_EVENT_VERSION = 1;
const MCP_TOOL_PREFIX = "mcp__";
const MCP_TOOL_SEPARATOR = "__";
/** The tag Pi's context-usage extension names the item of the adapter's `<project_instructions>` blocks by. */
const PROJECT_INSTRUCTIONS_ITEM = "project_instructions";
/** Pi's conversation categories that are rows of `conversationParts` under the same name. */
const CONVERSATION_PART_NAMES = ["user", "assistant", "thinking", "toolCalls", "toolResults"] as const;
/** Pi's conversation categories that `conversationParts.other` sums. */
const OTHER_CONVERSATION_CATEGORIES = ["summaries", "other"];

type ConversationPartName = (typeof CONVERSATION_PART_NAMES)[number];
type ConversationParts = NonNullable<ContextBreakdown["conversationParts"]>;

/** The tokens of each named item of a category, its share of the category's tokens by characters. */
type ReportedItem = { name: string; tokens: number };

/** What Pi's context-usage record reports for the contract's parts; `null`: the category is not in the record. */
export type PiContextReport = {
  /** `system` + `skills`, the `project_instructions` item included. */
  systemPrompt: number | null;
  /** The tokens of the `system` items named `project_instructions`: the context files' blocks; 0 when none. */
  projectInstructions: number;
  contextFiles: ReportedItem[] | null;
  tools: ReportedItem[] | null;
  skills: ReportedItem[] | null;
  /** The tokens of each of the five conversation categories the record has. */
  conversation: Partial<Record<ConversationPartName, number>>;
  /** `summaries` + `other`; 0 when the record has neither. */
  otherConversation: number;
  /** `null` when compaction is off or not reported. */
  compactionReserveTokens: number | null;
};

type DefinitionParts = Omit<ContextBreakdown, "usedTokens" | "windowTokens" | "conversation">;

/** One category of the record's `breakdown.categories`, as far as this module reads it. */
type PiCategory = { id: string; tokens: number; chars: number; items?: { name: string; chars: number }[] };

/** The record's `breakdown`, as far as this module reads it. */
type PiBreakdown = { categories: PiCategory[]; compaction?: Json };

/** A fork turn item, as far as finding the latest context-usage record reads it. */
type T3RecordItem = { id: string; runId: string | null; type: string; toolName?: string | null; updatedAt: string };

export async function contextBreakdown(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  definitions: ThreadDefinitions,
  id: SessionId,
): Promise<ContextBreakdown> {
  const thread = await requireSessionCapability(wire, capabilitiesOf, id, "contextUsage");
  const [usage, report, storedItems] = await Promise.all([
    contextUsage(wire, id),
    latestPiContextReport(wire, id),
    storedTranscript(wire, id),
  ]);
  const harness = thread.providerInstanceId as HarnessId;
  const transcriptItems = mapStoredItems(storedItems, harness);
  const held = definitions.held(id);
  const sizes = held === undefined ? {} : await knownSizes(harness, held);
  const breakdown = breakdownOf(usage, held, report, transcriptItems, sizes);
  if (breakdown === null) {
    throw unsupported(
      "contextUsage",
      `session ${id} was not created through this connection and its harness reported no context parts`,
    );
  }
  return breakdown;
}

/** The breakdown of `usage` into the parts; `null` when neither a definition nor a report gives them. */
export function breakdownOf(
  usage: ContextUsage,
  definition: HeldDefinition | undefined,
  report: PiContextReport | null,
  transcriptItems: readonly TranscriptItem[],
  sizes: KnownSizes = {},
): ContextBreakdown | null {
  const estimate = definition !== undefined ? estimatedParts(definition, sizes) : report !== null ? partsNamedByReport(report) : null;
  if (estimate === null) return null;
  const parts = report === null ? estimate : withReportedParts(estimate, report);
  const estimatedConversation = estimatedConversationParts(transcriptItems);
  const conversationParts = report === null ? estimatedConversation : withReportedConversation(estimatedConversation, report);
  const compactionReserveTokens = report?.compactionReserveTokens ?? null;
  return {
    usedTokens: usage.usedTokens,
    windowTokens: usage.windowTokens,
    ...parts,
    conversation: conversationOf(usage, parts),
    conversationParts,
    ...(compactionReserveTokens === null ? {} : { compactionReserveTokens }),
  };
}

/** The report in a `pi.widget/context_usage` record's output; `null` for anything not shaped as the extension writes it. */
export function readPiContextUsage(widgetOutput: Json | undefined): PiContextReport | null {
  const breakdown = recordedBreakdownOf(widgetOutput);
  if (breakdown === null) return null;
  const categoryById = new Map(breakdown.categories.map((category) => [category.id, category]));
  const systemCategories = ["system", "skills"].flatMap((categoryId) => categoryById.get(categoryId) ?? []);
  const itemsOf = (categoryId: string) => {
    const category = categoryById.get(categoryId);
    return category === undefined ? null : reportedItemsOf(category);
  };
  const projectInstructionItems = (itemsOf("system") ?? []).filter((item) => item.name === PROJECT_INSTRUCTIONS_ITEM);
  return {
    systemPrompt: systemCategories.length === 0 ? null : sum(systemCategories.map((category) => category.tokens)),
    projectInstructions: sumOfTokens(projectInstructionItems),
    contextFiles: itemsOf("contextFiles"),
    tools: itemsOf("tools"),
    skills: itemsOf("skills"),
    conversation: Object.fromEntries(
      CONVERSATION_PART_NAMES.flatMap((name) => {
        const category = categoryById.get(name);
        return category === undefined ? [] : [[name, category.tokens]];
      }),
    ),
    otherConversation: sum(OTHER_CONVERSATION_CATEGORIES.map((categoryId) => categoryById.get(categoryId)?.tokens ?? 0)),
    compactionReserveTokens: compactionReserveOf(breakdown.compaction),
  };
}

function estimatedParts(definition: HeldDefinition, sizes: KnownSizes): DefinitionParts {
  const skillCharacters = definition.skills.map((skill) => skill.name.length + skill.path.length);
  const systemPrompt = estimatedTokens(definition.systemPrompt.length + sum(skillCharacters));
  const [, ...skillShares] = sharesByCharacters(systemPrompt.tokens, [definition.systemPrompt.length, ...skillCharacters]);
  const toolRows = definition.tools.map((tool) => ({
    name: tool,
    tokens: sizes.builtinToolTokens?.[tool] ?? estimatedTokens(tool.length).tokens,
    estimated: true,
  }));
  return {
    systemPrompt,
    contextFiles: definition.contextFiles.map((file) => ({ path: file.path, ...estimatedTokens(file.block.length) })),
    builtinTools: { tokens: sumOfTokens(toolRows), estimated: true, ...withRows("tools", largestFirst(toolRows)) },
    mcpServers: definition.mcpServers.map((server) => {
      const listed = sizes.mcpTools?.get(server.name);
      if (listed === undefined) return { name: server.name, ...estimatedTokens(JSON.stringify(server).length) };
      const rows = listed.map((tool) => ({ name: tool.name, ...estimatedTokens(tool.characters) }));
      return { name: server.name, tokens: sumOfTokens(rows), estimated: true, ...withRows("tools", largestFirst(rows)) };
    }),
    ...withRows("skills", estimatedRows(definition.skills.map((skill) => skill.name), skillShares)),
  };
}

function largestFirst(rows: NamedTokenCount[]): NamedTokenCount[] {
  return [...rows].sort((first, second) => second.tokens - first.tokens);
}

/** The measured built-in tool sizes of `harness` and the tools each HTTP MCP server of `definition` lists. */
async function knownSizes(harness: HarnessId, definition: HeldDefinition): Promise<KnownSizes> {
  const driverKind = driverKindOf(harness);
  const httpServers = definition.mcpServers.filter((server): server is Extract<typeof server, { url: string }> => "url" in server);
  const mcpTools = new Map<string, McpToolSize[]>();
  if (httpServers.length > 0) {
    const { listMcpToolSizes } = await import("../tools/listTools");
    const listings = await Promise.all(httpServers.map((server) => listMcpToolSizes(server)));
    httpServers.forEach((server, index) => {
      const listing = listings[index];
      if (listing !== null && listing !== undefined) mcpTools.set(server.name, listing);
    });
  }
  return {
    ...(driverKind === undefined ? {} : { builtinToolTokens: BUILTIN_TOOL_TOKENS_BY_DRIVER[driverKind] }),
    mcpTools,
  };
}

function estimatedRows(names: string[], tokens: number[]): NamedTokenCount[] {
  return names.map((name, index) => ({ name, tokens: tokens[index]!, estimated: true }));
}

/** The estimated conversation parts: the characters of the transcript items of each kind, converted. */
function estimatedConversationParts(items: readonly TranscriptItem[]): ConversationParts {
  const characters: Record<ConversationPartName, number> = { user: 0, assistant: 0, thinking: 0, toolCalls: 0, toolResults: 0 };
  for (const item of items) {
    const counted = conversationCharactersOf(item);
    if (counted !== null) characters[counted.part] += counted.characters;
  }
  return {
    user: estimatedTokens(characters.user),
    assistant: estimatedTokens(characters.assistant),
    thinking: estimatedTokens(characters.thinking),
    toolCalls: estimatedTokens(characters.toolCalls),
    toolResults: estimatedTokens(characters.toolResults),
  };
}

/** The conversation part `item` counts towards and its characters; `null` for kinds that count towards none. */
function conversationCharactersOf(item: TranscriptItem): { part: ConversationPartName; characters: number } | null {
  switch (item.type) {
    case "user": {
      const texts = item.content.flatMap((part) => (part.type === "text" ? [part.text.length] : []));
      return { part: "user", characters: sum(texts) };
    }
    case "context_injected":
      return { part: "user", characters: item.text.length };
    case "assistant":
      return { part: "assistant", characters: item.text.length };
    case "reasoning":
      return { part: "thinking", characters: item.text.length };
    case "tool_call":
      return { part: "toolCalls", characters: item.name.length + JSON.stringify(item.input).length };
    case "tool_result":
      return { part: "toolResults", characters: item.output.length };
    default:
      return null;
  }
}

/** The record's conversation categories in place of the estimate, each missing one estimated; the estimate when it has none. */
function withReportedConversation(estimate: ConversationParts, report: PiContextReport): ConversationParts {
  const reportsConversation = CONVERSATION_PART_NAMES.some((name) => report.conversation[name] !== undefined);
  if (!reportsConversation) return estimate;
  const partOf = (name: ConversationPartName): TokenCount => {
    const reported = report.conversation[name];
    return reported === undefined ? estimate[name] : reportedTokens(reported);
  };
  return {
    user: partOf("user"),
    assistant: partOf("assistant"),
    thinking: partOf("thinking"),
    toolCalls: partOf("toolCalls"),
    toolResults: partOf("toolResults"),
    ...(report.otherConversation > 0 ? { other: reportedTokens(report.otherConversation) } : {}),
  };
}

/** Zero-token estimates for the context files and MCP servers a report names, for a session without a held definition. */
function partsNamedByReport(report: PiContextReport): DefinitionParts {
  const unknown = estimatedTokens(0);
  const serverNames = (report.tools ?? []).flatMap((tool) => serverNameIn(tool.name) ?? []);
  return {
    systemPrompt: unknown,
    contextFiles: (report.contextFiles ?? []).map((file) => ({ path: file.name, ...unknown })),
    builtinTools: unknown,
    mcpServers: [...new Set(serverNames)].map((name) => ({ name, ...unknown })),
  };
}

function withReportedParts(estimate: DefinitionParts, report: PiContextReport): DefinitionParts {
  const tools = report.tools;
  const serverNamesLongestFirst = estimate.mcpServers.map((server) => server.name).sort((first, second) => second.length - first.length);
  const serverOf = (toolName: string) =>
    serverNamesLongestFirst.find((name) => toolName.startsWith(mcpToolPrefixOf(name)));
  const builtinTools = tools?.filter((tool) => serverOf(tool.name) === undefined);
  const isContextFilesReportedByPath = (report.contextFiles ?? []).length > 0;
  const isProjectInstructionsSplit =
    !isContextFilesReportedByPath && report.projectInstructions > 0 && estimate.contextFiles.length > 0;
  const contextFiles = isProjectInstructionsSplit
    ? splitByEstimate(report.projectInstructions, estimate.contextFiles)
    : estimate.contextFiles.map((file) => {
        const reported = report.contextFiles?.filter((item) => item.name === file.path);
        return { path: file.path, ...replacedBy(reported, file) };
      });
  const tokensMovedToFiles = isProjectInstructionsSplit ? report.projectInstructions : 0;
  const skillRows = report.skills === null ? (estimate.skills ?? []) : report.skills.map(reportedRow);
  return {
    systemPrompt:
      report.systemPrompt === null ? estimate.systemPrompt : reportedTokens(report.systemPrompt - tokensMovedToFiles),
    contextFiles,
    builtinTools:
      builtinTools === undefined
        ? estimate.builtinTools
        : { ...reportedTokens(sumOfTokens(builtinTools)), ...withRows("tools", builtinTools.map(reportedRow)) },
    mcpServers: estimate.mcpServers.map((server) => {
      const reported = tools?.filter((tool) => serverOf(tool.name) === server.name) ?? [];
      if (reported.length === 0) return { name: server.name, tokens: server.tokens, estimated: server.estimated };
      const toolRows = reported.map((tool) => reportedRow({ ...tool, name: tool.name.slice(mcpToolPrefixOf(server.name).length) }));
      return { name: server.name, ...reportedTokens(sumOfTokens(reported)), ...withRows("tools", toolRows) };
    }),
    ...withRows("skills", skillRows),
  };
}

/** `total` reported tokens over `files` in proportion to their estimates (equally when all are 0), summing to `total`. */
function splitByEstimate(total: number, files: DefinitionParts["contextFiles"]): DefinitionParts["contextFiles"] {
  const shares = sharesByCharacters(total, files.map((file) => file.tokens));
  return files.map((file, index) => ({ path: file.path, ...reportedTokens(shares[index]!) }));
}

/** `total` split over `weights` in proportion (equally when all are 0), the shares summing to exactly `total`. */
function sharesByCharacters(total: number, weights: number[]): number[] {
  const weightTotal = sum(weights);
  const shares = weightTotal > 0 ? weights : weights.map(() => 1);
  const shareTotal = weightTotal > 0 ? weightTotal : weights.length;
  let cumulativeShare = 0;
  let assignedTokens = 0;
  return shares.map((share) => {
    cumulativeShare += share;
    const assignedUpToHere = Math.round((total * cumulativeShare) / shareTotal);
    const tokens = assignedUpToHere - assignedTokens;
    assignedTokens = assignedUpToHere;
    return tokens;
  });
}

/** `{ [key]: rows }` largest first, ties by name; `{}` for no rows, so the field is absent. */
function withRows<Key extends string>(key: Key, rows: NamedTokenCount[]): { [K in Key]?: NamedTokenCount[] } {
  if (rows.length === 0) return {};
  const sortedRows = [...rows].sort((first, second) => second.tokens - first.tokens || first.name.localeCompare(second.name));
  return { [key]: sortedRows } as { [K in Key]?: NamedTokenCount[] };
}

function reportedRow(item: ReportedItem): NamedTokenCount {
  return { name: item.name, ...reportedTokens(item.tokens) };
}

/** The reported items' tokens, or the estimate when none was reported. */
function replacedBy(reported: ReportedItem[] | undefined, estimate: TokenCount): TokenCount {
  const isReported = reported !== undefined && reported.length > 0;
  return isReported ? reportedTokens(sumOfTokens(reported)) : { tokens: estimate.tokens, estimated: estimate.estimated };
}

/** The reserve of a record's `compaction`; `null` unless compaction is enabled with a valid reserve. */
function compactionReserveOf(compaction: Json | undefined): number | null {
  if (!isObject(compaction) || compaction.enabled !== true) return null;
  const reserveTokens = compaction.reserveTokens;
  return isCount(reserveTokens) ? reserveTokens : null;
}

function conversationOf(usage: ContextUsage, parts: DefinitionParts): TokenCount {
  const partCounts = [parts.systemPrompt, ...parts.contextFiles, parts.builtinTools, ...parts.mcpServers];
  const remainder = usage.usedTokens - sumOfTokens(partCounts);
  return { tokens: Math.max(0, remainder), estimated: partCounts.some((part) => part.estimated) };
}

function mcpToolPrefixOf(serverName: string): string {
  return `${MCP_TOOL_PREFIX}${serverName}${MCP_TOOL_SEPARATOR}`;
}

/** The `<server>` of a tool named `mcp__<server>__<tool>`, cut at the first separator; `null` for any other tool. */
function serverNameIn(toolName: string): string | null {
  if (!toolName.startsWith(MCP_TOOL_PREFIX)) return null;
  const rest = toolName.slice(MCP_TOOL_PREFIX.length);
  const separatorIndex = rest.indexOf(MCP_TOOL_SEPARATOR);
  return separatorIndex > 0 ? rest.slice(0, separatorIndex) : null;
}

function reportedItemsOf(category: PiCategory): ReportedItem[] {
  const tokensPerCharacter = category.chars > 0 ? category.tokens / category.chars : 0;
  return (category.items ?? []).map((item) => ({ name: item.name, tokens: Math.round(item.chars * tokensPerCharacter) }));
}

/** The record's breakdown; `null` unless the output is the extension's one-line `context_usage` event. */
function recordedBreakdownOf(widgetOutput: Json | undefined): PiBreakdown | null {
  const lines = isObject(widgetOutput) ? widgetOutput.lines : undefined;
  if (!Array.isArray(lines) || typeof lines[0] !== "string") return null;
  const event = parsedJson(lines[0]);
  const isContextUsageEvent =
    isObject(event) && event.type === CONTEXT_USAGE_EVENT_TYPE && event.version === CONTEXT_USAGE_EVENT_VERSION;
  if (!isContextUsageEvent || !isObject(event.breakdown)) return null;
  const { categories, compaction } = event.breakdown;
  const hasValidCategories = Array.isArray(categories) && categories.every(isPiCategory);
  return hasValidCategories ? { categories, compaction } : null;
}

function isPiCategory(value: Json): value is PiCategory {
  if (!isObject(value)) return false;
  const hasCounts = typeof value.id === "string" && isCount(value.tokens) && isCount(value.chars);
  const items = value.items;
  const hasValidItems =
    items === undefined ||
    (Array.isArray(items) && items.every((item) => isObject(item) && typeof item.name === "string" && isCount(item.chars)));
  return hasCounts && hasValidItems;
}

function isCount(value: Json | undefined): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function isObject(value: Json | undefined): value is { [key: string]: Json } {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parsedJson(text: string): Json | undefined {
  try {
    return JSON.parse(text) as Json;
  } catch {
    return undefined;
  }
}

function estimatedTokens(characters: number): TokenCount {
  return { tokens: Math.ceil(characters / CHARACTERS_PER_TOKEN), estimated: true };
}

function reportedTokens(tokens: number): TokenCount {
  return { tokens, estimated: false };
}

function sumOfTokens(counts: { tokens: number }[]): number {
  return sum(counts.map((count) => count.tokens));
}

function sum(values: number[]): number {
  return values.reduce((total, value) => total + value, 0);
}

/** The report of the session's latest context-usage record outside rolled back runs; `null` when there is none. */
async function latestPiContextReport(wire: Wire, id: SessionId): Promise<PiContextReport | null> {
  const { turnItems, runs } = await translatingWireErrors(
    wire.call<{ turnItems: T3RecordItem[]; runs: Pick<T3Run, "id" | "status">[] }>(
      "orchestration.getThreadProjection",
      { threadId: id, fields: ["turnItems", "runs"] },
    ),
  );
  const rolledBackRunIds = new Set(runs.filter((run) => run.status === "rolled_back").map((run) => run.id));
  const isRolledBack = (item: T3RecordItem) => item.runId !== null && rolledBackRunIds.has(item.runId);
  const records = turnItems.filter((item) => item.toolName === CONTEXT_USAGE_TOOL_NAME && !isRolledBack(item));
  const latest = records.reduce<T3RecordItem | null>(
    (current, item) => (current === null || Date.parse(item.updatedAt) >= Date.parse(current.updatedAt) ? item : current),
    null,
  );
  if (latest === null) return null;
  // The projection withholds tool outputs; the whole item carries it.
  const { item } = await translatingWireErrors(
    wire.call<{ item: { output?: Json } }>("orchestration.getTurnItem", { threadId: id, itemId: latest.id }),
  );
  return readPiContextUsage(item.output);
}
