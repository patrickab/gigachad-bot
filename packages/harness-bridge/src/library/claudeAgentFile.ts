// Claude's agent file (`*.md` with frontmatter) as a general agent (contract `agent-library`), and the reading of
// Claude's frontmatter and tool names that a bundle shares with it.
// - Whatever has no effect here becomes an `unapplied` entry with a sentence for the owner; nothing is dropped silently
// - Claude reads frontmatter leniently: an unquoted one-line value holding `: ` or going on behind a list (`[a] [b]`) is no
//   YAML, so it is quoted and read again
// - A field written without a value counts as absent, as in the owner's agent files
// Works with `types.ts` (`AgentFormat`), `../places/layerFile.ts` (the frontmatter split, the thinking levels) and
// `claudeBundle.ts`, which reads the agent files of a bundle through it.
import { readFile, stat } from "node:fs/promises";
import { basename } from "node:path";
import type { AgentLayers } from "../agents/types";
import { EngineError, type BuiltinTool } from "../contract";
import { isThinkingLevel, splitFrontmatter } from "../places/layerFile";
import type { AgentFormat, LibraryItem } from "./types";

export type UnappliedField = LibraryItem["unapplied"][number];
export type AgentFormatResult = NonNullable<Awaited<ReturnType<AgentFormat["read"]>>>;
export type ClaudeFile = { fields: Record<string, unknown>; body: string };

const FRONTMATTER = /^---[ \t]*\r?\n(?:[\s\S]*?\r?\n)?---[ \t]*(?=\r?\n|$)/;
/** A one-line value that is plain text to a person: it holds a colon YAML takes for a mapping, or goes on behind a list. */
const UNQUOTED_VALUE = /^([\w-]+):[ \t]+([^\s"'[{|>&*!%@`#].*:(?:[ \t].*)?|\[[^\]]*\][ \t]*[^\s#].*)$/gm;
/** A comma that does not stand inside the parentheses of a pattern. */
const TOOL_SEPARATOR = /,(?![^(]*\))/;
const TOOL_WITH_LIMIT = /^([^(]+?)\s*(?:\((.*)\))?$/s;
const MCP_TOOL = /^mcp__(?:plugin_[^_]+_)?(.+?)(?:__(.+))?$/;
const EVERYTHING = "*";
const INHERITED_MODEL = "inherit";

const TOOL_NAMES = new Map<string, BuiltinTool>([
  ["Read", "read"],
  ["Write", "write"],
  ["Edit", "edit"],
  ["MultiEdit", "edit"],
  ["Bash", "bash"],
  ["Grep", "grep"],
  ["Glob", "find"],
  ["LS", "ls"],
  ["WebFetch", "web_fetch"],
  ["WebSearch", "web_search"],
]);

/** For the fields whose loss changes what the agent may do or knows. */
const FIELD_TEXTS = new Map([
  ["disallowedTools", "The agent file forbids some tools, which has no effect here: the agent may use them."],
  ["permissionMode", "The agent file sets how Claude asks for permission, which has no effect here."],
  ["maxTurns", "The agent file limits the number of turns, which has no effect here."],
  ["skills", "The agent file names skills to load, which has no effect here."],
  ["mcpServers", "The agent file names MCP servers, which are not connected here."],
  ["hooks", "The hooks of the agent file do not run here."],
]);

export async function readClaudeAgentFile(path: string): Promise<AgentFormatResult | null> {
  if (!path.endsWith(".md") || !(await isFile(path))) return null;
  const file = parseClaudeFile(await readFile(path, "utf8"), path);
  if (file === null) return null;

  const { name, description } = file.fields;
  if (!isFilledString(name) || !isFilledString(description) || file.body === "") {
    const required = { name, description, "a prompt below its frontmatter": file.body };
    const missing = Object.entries(required).filter(([, value]) => !isFilledString(value));
    const missingNames = missing.map(([field]) => field).join(", ");
    throw new EngineError("invalid_input", `The agent file ${basename(path)} lacks ${missingNames}`);
  }
  const { layers, unapplied } = claudeLayers(file.fields);
  return { agent: { name, description, prompt: file.body, layers }, skills: [], connectors: [], unapplied };
}

/** null: the text has no frontmatter. `EngineError` `invalid_input` when it has one that cannot be read. */
export function parseClaudeFile(text: string, path: string): ClaudeFile | null {
  if (!FRONTMATTER.test(text)) return null;
  const { frontmatter, body } = splitLeniently(text, path);
  const writtenFields = Object.entries(frontmatter).filter(([, value]) => value !== null);
  return { fields: Object.fromEntries(writtenFields), body: body.trim() };
}

/**
 * The layers an agent file's fields give, and an entry for each other field but `name` and `description`.
 * `connectors`: the names of those that come with the agent.
 */
export function claudeLayers(
  fields: ClaudeFile["fields"],
  connectors: readonly string[] = [],
): { layers: AgentLayers; unapplied: UnappliedField[] } {
  const { name: _name, description: _description, model, effort, tools, ...others } = fields;
  const layers: AgentLayers = {};
  const unapplied: UnappliedField[] = [];

  if (isFilledString(model)) {
    if (!isInheritedModel(model)) layers.model = { alias: model };
  } else if (model !== undefined) {
    unapplied.push({ field: "model", text: "The model is not written as a name, so the default model is used." });
  }
  if (isThinkingLevel(effort)) layers.thinking = effort;
  else if (effort !== undefined) {
    unapplied.push({ field: "effort", text: `The effort "${effort}" does not exist here, so the default is used.` });
  }
  const listedTools = tools === undefined ? undefined : claudeTools(tools, connectors, unapplied);
  if (listedTools !== undefined) layers.tools = listedTools;

  for (const field of Object.keys(others)) {
    const text = FIELD_TEXTS.get(field) ?? `The field "${field}" of the agent file has no effect here.`;
    unapplied.push({ field, text });
  }
  return { layers, unapplied };
}

export function isInheritedModel(model: unknown): boolean {
  return model === INHERITED_MODEL;
}

export function isFilledString(value: unknown): value is string {
  return typeof value === "string" && value.trim() !== "";
}

async function isFile(path: string): Promise<boolean> {
  return stat(path).then((entry) => entry.isFile(), () => false);
}

function splitLeniently(text: string, path: string): { frontmatter: Record<string, unknown>; body: string } {
  const invalid = (issues: string[]) =>
    new EngineError("invalid_input", `The file ${basename(path)} cannot be read: ${issues.join("; ")}`);
  try {
    return splitFrontmatter(text, "agent", invalid);
  } catch {
    // The second reading reports whatever quoting does not repair.
    return splitFrontmatter(text.replace(FRONTMATTER, quotePlainValues), "agent", invalid);
  }
}

function quotePlainValues(frontmatter: string): string {
  return frontmatter.replace(UNQUOTED_VALUE, (_line, key: string, value: string) => {
    return `${key}: ${JSON.stringify(value.trimEnd())}`;
  });
}

/** Our names of the listed tools; undefined: no restriction. */
function claudeTools(
  value: unknown,
  connectors: readonly string[],
  unapplied: UnappliedField[],
): string[] | undefined {
  const written = splitTools(value);
  if (written.includes(EVERYTHING)) return undefined;

  const tools = new Set<string>();
  const wholeConnectors = new Set<string>();
  const reportUnapplied = (text: string) => unapplied.push({ field: "tools", text });

  for (const entry of written) {
    const [, name = entry, limit] = TOOL_WITH_LIMIT.exec(entry) ?? [];
    const tool = TOOL_NAMES.get(name);
    const [, connector, connectorTool = EVERYTHING] = MCP_TOOL.exec(name) ?? [];
    const isWholeConnector = connector !== undefined && connectorTool.includes(EVERYTHING);
    const isUnknown = tool === undefined && connector === undefined;

    if (isUnknown || (isWholeConnector && !connectors.includes(connector))) {
      reportUnapplied(`The tool "${entry}" does not exist here and is left out.`);
      continue;
    }
    if (tool !== undefined) tools.add(tool);
    else if (isWholeConnector) wholeConnectors.add(connector!);
    else tools.add(`${connector}/${connectorTool}`);

    const isPatternOfConnector = isWholeConnector && connectorTool !== EVERYTHING;
    if (limit !== undefined || isPatternOfConnector) {
      reportUnapplied(`The limit in "${entry}" has no effect here: the agent may use all of it.`);
    }
  }
  // A connector brings all its tools only while the list names none of them.
  return [...tools].filter((tool) => !wholeConnectors.has(tool.split("/")[0]!));
}

function splitTools(value: unknown): string[] {
  const entries = Array.isArray(value) ? value : [value];
  if (!entries.every((entry) => typeof entry === "string")) {
    throw new EngineError("invalid_input", "The tools of the agent file must be names, as a list or separated by commas");
  }
  const names = entries.flatMap((entry) => entry.split(TOOL_SEPARATOR));
  return names.map((name) => name.trim()).filter((name) => name !== "");
}
