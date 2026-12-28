// Splits a session's used tokens into the parts of a `ContextBreakdown`: estimated from its agent definition and
// transcript, and replaced part by part by what Pi's context-usage extension reported.
import type {
  AgentDefinition,
  ContextBreakdown,
  ContextUsage,
  Json,
  McpServer,
  NamedTokenCount,
  TokenCount,
  TranscriptItem,
} from "harness-bridge";
import { isPlainObject, parsedJson } from "../values";

/** A rule of thumb, for estimates only. */
export const CHARACTERS_PER_TOKEN = 4;
const CONTEXT_USAGE_EVENT_TYPE = "context_usage";
const CONTEXT_USAGE_EVENT_VERSION = 1;
const MCP_TOOL_PREFIX = "mcp__";
const MCP_TOOL_SEPARATOR = "__";
/** The `system` item that holds a definition's system prompt, context files' blocks included. */
const PREAMBLE_ITEM = "preamble";
const CONVERSATION_PART_NAMES = ["user", "assistant", "thinking", "toolCalls", "toolResults"] as const;
const OTHER_CONVERSATION_CATEGORIES = ["summaries", "other"];

export const CONTEXT_USAGE_WIDGET_KEY = "context_usage";

/** A definition as the breakdown sizes it: each context file as the block the agent gets. */
export type SizedDefinition = Pick<AgentDefinition, "systemPrompt" | "tools" | "skills" | "mcpServers"> & {
  contextFiles: { path: string; block: string }[];
};

const NO_DEFINITION: SizedDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };

type ConversationPartName = (typeof CONVERSATION_PART_NAMES)[number];
type ConversationParts = NonNullable<ContextBreakdown["conversationParts"]>;

type ReportedItem = { name: string; tokens: number };

/** The tokens Pi's context-usage extension reports for the contract's parts; `null` where it reports none. */
export type PiContextReport = {
  /** Includes the skills' and the preamble's tokens. */
  systemPrompt: number | null;
  /** `null` when the report has no such item. */
  preamble: { tokens: number; characters: number } | null;
  /** Files Pi loaded itself, as it does for a session without a definition; named by path. */
  contextFiles: ReportedItem[];
  tools: ReportedItem[] | null;
  skills: ReportedItem[] | null;
  conversation: Partial<Record<ConversationPartName, number>>;
  otherConversation: number;
  /** Also `null` when compaction is off. */
  compactionReserveTokens: number | null;
};

type DefinitionParts = Omit<ContextBreakdown, "usedTokens" | "windowTokens" | "conversation">;

type PiCategory = { id: string; tokens: number; chars: number; items?: { name: string; chars: number }[] };

type PiBreakdown = { categories: PiCategory[]; compaction?: Json };

/** The breakdown of `usage`. Without a `definition` its parts are those `report` names; with neither, all is conversation. */
export function breakdownOf(
  usage: ContextUsage,
  definition: SizedDefinition | undefined,
  report: PiContextReport | null,
  transcriptItems: readonly TranscriptItem[],
): ContextBreakdown {
  const parts = partsOf(definition, report);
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

/** The report in the lines of the extension's widget; `null` for anything not shaped as the extension writes it. */
export function readPiContextUsage(widgetLines: unknown): PiContextReport | null {
  const breakdown = recordedBreakdownOf(widgetLines);
  if (breakdown === null) return null;
  const categoryById = new Map(breakdown.categories.map((category) => [category.id, category]));
  const systemCategories = ["system", "skills"].flatMap((categoryId) => categoryById.get(categoryId) ?? []);
  const itemsOf = (categoryId: string) => {
    const category = categoryById.get(categoryId);
    return category === undefined ? null : reportedItemsOf(category);
  };
  return {
    systemPrompt: systemCategories.length === 0 ? null : sum(systemCategories.map((category) => category.tokens)),
    preamble: preambleOf(categoryById.get("system")),
    contextFiles: itemsOf("contextFiles") ?? [],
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

/** `report` for a later turn than its own: its conversation numbers are out of date, the prompt's still hold. */
export function withoutConversation(report: PiContextReport): PiContextReport {
  return { ...report, conversation: {}, otherConversation: 0 };
}

function partsOf(definition: SizedDefinition | undefined, report: PiContextReport | null): DefinitionParts {
  if (report === null) return estimatedParts(definition ?? NO_DEFINITION);
  if (definition === undefined) return withReportedParts(partsNamedByReport(report), report);
  return withContextFilesSplitOff(withReportedParts(estimatedParts(definition), report), definition, report.preamble);
}

function estimatedParts(definition: SizedDefinition): DefinitionParts {
  const skillCharacters = definition.skills.map((skill) => skill.name.length + skill.path.length);
  const systemPrompt = estimatedTokens(definition.systemPrompt.length + sum(skillCharacters));
  const [, ...skillShares] = proportionalShares(systemPrompt.tokens, [definition.systemPrompt.length, ...skillCharacters]);
  const toolRows = definition.tools.map((tool) => ({
    name: tool,
    tokens: estimatedTokens(tool.length).tokens,
    estimated: true,
  }));
  return {
    systemPrompt,
    contextFiles: definition.contextFiles.map((file) => ({ path: file.path, ...estimatedTokens(file.block.length) })),
    builtinTools: { tokens: sumOfTokens(toolRows), estimated: true, ...withRows("tools", largestFirst(toolRows)) },
    mcpServers: definition.mcpServers.map((server) => ({
      name: server.name,
      ...estimatedTokens(charactersFromTheStart(server)),
    })),
    ...withRows("skills", estimatedRows(definition.skills.map((skill) => skill.name), skillShares)),
  };
}

/** The characters of `server` that the model has before it looks for tools: of an on-demand one no tool definitions. */
function charactersFromTheStart(server: McpServer): number {
  if (server.isOnDemand !== true) return JSON.stringify(server).length;
  return server.name.length + (server.description ?? "").length;
}

function largestFirst(rows: NamedTokenCount[]): NamedTokenCount[] {
  return [...rows].sort((first, second) => second.tokens - first.tokens);
}

function estimatedRows(names: string[], tokens: number[]): NamedTokenCount[] {
  return names.map((name, index) => ({ name, tokens: tokens[index]!, estimated: true }));
}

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

/** The parts of a session without a definition: the context files as reported, a zero-token estimate for all others. */
function partsNamedByReport(report: PiContextReport): DefinitionParts {
  const unknown = estimatedTokens(0);
  const serverNames = (report.tools ?? []).flatMap((tool) => serverNameIn(tool.name) ?? []);
  return {
    systemPrompt: unknown,
    contextFiles: report.contextFiles.map((file) => ({ path: file.name, ...reportedTokens(file.tokens) })),
    builtinTools: unknown,
    mcpServers: [...new Set(serverNames)].map((name) => ({ name, ...unknown })),
  };
}

/** `estimate` with every part but the context files replaced where `report` has it. */
function withReportedParts(estimate: DefinitionParts, report: PiContextReport): DefinitionParts {
  const tools = report.tools;
  const serverNamesLongestFirst = estimate.mcpServers.map((server) => server.name).sort((first, second) => second.length - first.length);
  const serverOf = (toolName: string) =>
    serverNamesLongestFirst.find((name) => toolName.startsWith(mcpToolPrefixOf(name)));
  const builtinTools = tools?.filter((tool) => serverOf(tool.name) === undefined);
  const skillRows = report.skills === null ? (estimate.skills ?? []) : report.skills.map(reportedRow);
  return {
    systemPrompt: report.systemPrompt === null ? estimate.systemPrompt : reportedTokens(report.systemPrompt),
    contextFiles: estimate.contextFiles,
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

/** Moves the context files' share of the preamble, by characters, from the system prompt to the files. */
function withContextFilesSplitOff(
  parts: DefinitionParts,
  { contextFiles }: SizedDefinition,
  preamble: PiContextReport["preamble"],
): DefinitionParts {
  if (preamble === null || contextFiles.length === 0) return parts;
  const blockCharacters = contextFiles.map((file) => file.block.length);
  const filesShare = Math.min(1, sum(blockCharacters) / preamble.characters);
  const fileTokens = Math.round(preamble.tokens * filesShare);
  const shares = proportionalShares(fileTokens, blockCharacters);
  return {
    ...parts,
    systemPrompt: reportedTokens(parts.systemPrompt.tokens - fileTokens),
    contextFiles: contextFiles.map((file, index) => ({ path: file.path, ...reportedTokens(shares[index]!) })),
  };
}

/** `total` split in proportion to `weights`, equally when all are 0; the shares sum to exactly `total`. */
function proportionalShares(total: number, weights: number[]): number[] {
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

function compactionReserveOf(compaction: Json | undefined): number | null {
  if (!isPlainObject(compaction) || compaction.enabled !== true) return null;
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

function preambleOf(system: PiCategory | undefined): PiContextReport["preamble"] {
  if (system === undefined) return null;
  const index = (system.items ?? []).findIndex((item) => item.name === PREAMBLE_ITEM);
  if (index === -1) return null;
  return { tokens: reportedItemsOf(system)[index]!.tokens, characters: system.items![index]!.chars };
}

function recordedBreakdownOf(widgetLines: unknown): PiBreakdown | null {
  if (!Array.isArray(widgetLines) || typeof widgetLines[0] !== "string") return null;
  const event = parsedJson(widgetLines[0]);
  const isContextUsageEvent =
    isPlainObject(event) && event.type === CONTEXT_USAGE_EVENT_TYPE && event.version === CONTEXT_USAGE_EVENT_VERSION;
  if (!isContextUsageEvent || !isPlainObject(event.breakdown)) return null;
  const { categories, compaction } = event.breakdown;
  const hasValidCategories = Array.isArray(categories) && categories.every(isPiCategory);
  return hasValidCategories ? { categories, compaction } : null;
}

function isPiCategory(value: Json): value is PiCategory {
  if (!isPlainObject(value)) return false;
  const hasCounts = typeof value.id === "string" && isCount(value.tokens) && isCount(value.chars);
  const items = value.items;
  const hasValidItems =
    items === undefined ||
    (Array.isArray(items) &&
      items.every((item) => isPlainObject(item) && typeof item.name === "string" && isCount(item.chars)));
  return hasCounts && hasValidItems;
}

function isCount(value: Json | undefined): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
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
