// `loadRole`: reads a `<name>.role.md` file into a `Role` (contract `role-files`, section "Format").
// The frontmatter is YAML parsed by `Bun.YAML.parse`; the body after it is the system prompt.
// Invariants:
// - every problem of one file lands in one `RoleError` `invalid`, each issue starting with the field it names;
//   only a missing file (`not_found`), an unreadable file, a missing or non-mapping frontmatter and bad YAML stop the check early
// - relative paths resolve against the role file's directory, a leading `~` against the home directory;
//   `workspace:` context files stay relative, `runRole` resolves them per run
// - a field left out or written empty (`tools:`) takes its default
// - a `harness.<id>` mapping (contract `role-files-per-harness`): its `contextFiles` is that harness's own list, read
//   like the global one and never part of its extras; the remaining keys are its extras, none left means no extras;
//   `agentDirEntries` and `settingsKeys` are validated wherever they appear, entries through `agentDirEntryIssue`
//   alone; `agentDirCopies` (contract `pi-agent-dir-files`) likewise, through `agentDirFileIssue` and, when the
//   block's `agentDirEntries` is a list of strings, `overlappingAgentDirEntry`; it stays in the extras unchanged and
//   no file is read for it; a non-mapping value stays opaque extras
// Works with `role.ts` (the `Role` shape and `RoleError`) and `../contract` (the tool and thinking-level types, the
// agent-dir entry and copy rules).
import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import {
  agentDirEntryIssue,
  agentDirFileIssue,
  overlappingAgentDirEntry,
  type BuiltinTool,
  type HarnessId,
  type Json,
  type JsonSchema,
  type McpServer,
  type ModelId,
  type ThinkingLevel,
} from "../contract";
import { RoleError, type Role } from "./role";

const ROLE_FILE_SUFFIX = ".role.md";
const FRONTMATTER_DELIMITER = "---";

// Records keyed by the union: the compiler refuses a missing or an extra value.
const BUILTIN_TOOLS: Record<BuiltinTool, true> = {
  read: true,
  write: true,
  edit: true,
  bash: true,
  grep: true,
  find: true,
  ls: true,
  web_fetch: true,
  web_search: true,
  browser: true,
};
const THINKING_LEVELS: Record<ThinkingLevel, true> = {
  off: true,
  minimal: true,
  low: true,
  medium: true,
  high: true,
  xhigh: true,
  max: true,
};

const ROLE_FIELDS = [
  "name",
  "tools",
  "mcpServers",
  "serverTools",
  "skills",
  "contextFiles",
  "defaults",
  "handoff",
  "harness",
];
const DEFAULTS_FIELDS = ["harness", "model", "thinking"];
const COMMAND_SERVER_FIELDS = ["name", "command", "args", "env"];
const URL_SERVER_FIELDS = ["name", "url", "headers"];
const HARNESS_CONTEXT_FILES_FIELD = "contextFiles";

type ContextFile = Role["contextFiles"][number];
type Defaults = Role["defaults"];
type HarnessBlocks = Pick<Role, "harnessExtras" | "harnessContextFiles">;

export async function loadRole<H = unknown>(path: string): Promise<Role<H>> {
  const rolePath = resolve(expandHome(path));
  const text = await readRoleFile(rolePath);
  const { frontmatter, body } = splitFrontmatter(text, rolePath);
  const directory = dirname(rolePath);
  const issues: string[] = [];

  reportUnknownFields(frontmatter, ROLE_FIELDS, "", issues);
  const name = readName(frontmatter.name, rolePath, issues);
  const tools = readTools(frontmatter.tools ?? [], issues);
  const mcpServers = readMcpServers(frontmatter.mcpServers ?? [], issues);
  const serverTools = readServerTools(frontmatter.serverTools ?? {}, issues);
  const skills = readSkills(frontmatter.skills ?? [], directory, issues);
  const contextFiles = await readContextFiles(frontmatter.contextFiles ?? [], "contextFiles", directory, issues);
  const defaults = readDefaults(frontmatter.defaults, issues);
  const handoffSchema = await readHandoffSchema(frontmatter.handoff, directory, issues);
  const { harnessExtras, harnessContextFiles } = await readHarnessBlocks(frontmatter.harness ?? {}, directory, issues);

  if (issues.length > 0 || defaults === null) throw new RoleError("invalid", rolePath, issues);
  return {
    name,
    path: rolePath,
    defaults,
    hasHandoff: handoffSchema !== null,
    systemPrompt: body,
    tools,
    mcpServers,
    skills,
    contextFiles,
    handoffSchema,
    harnessExtras,
    harnessContextFiles,
    serverTools,
  };
}

async function readRoleFile(rolePath: string): Promise<string> {
  try {
    return await readFile(rolePath, "utf8");
  } catch (error) {
    const isMissing = (error as NodeJS.ErrnoException).code === "ENOENT";
    if (isMissing) throw new RoleError("not_found", rolePath, ["role file does not exist"]);
    throw new RoleError("invalid", rolePath, [`role file cannot be read: ${errorMessage(error)}`]);
  }
}

/** Split the file into its parsed frontmatter and the body without leading and trailing blank lines. */
function splitFrontmatter(text: string, rolePath: string): { frontmatter: Record<string, unknown>; body: string } {
  const lines = text.split(/\r?\n/);
  const isDelimiter = (line: string) => line.replace(/\r$/, "") === FRONTMATTER_DELIMITER;
  const closingIndex = lines.findIndex((line, index) => index > 0 && isDelimiter(line));
  const hasFrontmatter = lines.length > 0 && isDelimiter(lines[0]!) && closingIndex !== -1;
  if (!hasFrontmatter) {
    throw new RoleError("invalid", rolePath, ["frontmatter: the file must start with a `---` line and close it with another"]);
  }

  let frontmatter: unknown;
  try {
    frontmatter = Bun.YAML.parse(lines.slice(1, closingIndex).join("\n"));
  } catch (error) {
    throw new RoleError("invalid", rolePath, [`frontmatter: invalid YAML: ${errorMessage(error)}`]);
  }
  if (!isRecord(frontmatter)) throw new RoleError("invalid", rolePath, ["frontmatter: must be a YAML mapping"]);

  const bodyLines = lines.slice(closingIndex + 1);
  const isBlank = (line: string) => line.trim() === "";
  while (bodyLines.length > 0 && isBlank(bodyLines[0]!)) bodyLines.shift();
  while (bodyLines.length > 0 && isBlank(bodyLines.at(-1)!)) bodyLines.pop();
  return { frontmatter, body: bodyLines.join("\n") };
}

function readName(value: unknown, rolePath: string, issues: string[]): string {
  if (typeof value !== "string" || value === "") {
    issues.push("name: required, must be a non-empty string");
    return "";
  }
  const fileName = basename(rolePath);
  if (!fileName.endsWith(ROLE_FILE_SUFFIX)) {
    issues.push(`name: the role file must be named <name>${ROLE_FILE_SUFFIX}, got ${fileName}`);
    return value;
  }
  const stem = fileName.slice(0, -ROLE_FILE_SUFFIX.length);
  if (value !== stem) issues.push(`name: "${value}" differs from the file stem "${stem}"`);
  return value;
}

function readTools(value: unknown, issues: string[]): BuiltinTool[] {
  if (!isStringArray(value)) {
    issues.push("tools: must be a list of tool names");
    return [];
  }
  const tools: BuiltinTool[] = [];
  value.forEach((tool, index) => {
    if (isBuiltinTool(tool)) tools.push(tool);
    else issues.push(`tools[${index}]: unknown tool "${tool}", expected one of ${Object.keys(BUILTIN_TOOLS).join(", ")}`);
  });
  return tools;
}

function readMcpServers(value: unknown, issues: string[]): McpServer[] {
  if (!Array.isArray(value)) {
    issues.push("mcpServers: must be a list");
    return [];
  }
  return value.flatMap((server, index) => readMcpServer(server, `mcpServers[${index}]`, issues) ?? []);
}

function readMcpServer(value: unknown, field: string, issues: string[]): McpServer | null {
  if (!isRecord(value)) {
    issues.push(`${field}: must be a mapping`);
    return null;
  }
  const isCommandServer = "command" in value;
  if (isCommandServer === "url" in value) {
    issues.push(`${field}: must have exactly one of \`command\` or \`url\``);
    return null;
  }
  const issueCountBefore = issues.length;
  if (typeof value.name !== "string") issues.push(`${field}.name: required, must be a string`);
  if (isCommandServer) {
    reportUnknownFields(value, COMMAND_SERVER_FIELDS, `${field}.`, issues);
    if (typeof value.command !== "string") issues.push(`${field}.command: must be a string`);
    if (!isStringArray(value.args)) issues.push(`${field}.args: required, must be a list of strings`);
    if (value.env !== undefined && !isStringRecord(value.env)) issues.push(`${field}.env: must map names to strings`);
  } else {
    reportUnknownFields(value, URL_SERVER_FIELDS, `${field}.`, issues);
    if (typeof value.url !== "string") issues.push(`${field}.url: must be a string`);
    if (value.headers !== undefined && !isStringRecord(value.headers)) {
      issues.push(`${field}.headers: must map names to strings`);
    }
  }
  // Checked field by field above, unknown fields refused: the value is exactly an `McpServer`.
  return issues.length === issueCountBefore ? (value as McpServer) : null;
}

function readServerTools(value: unknown, issues: string[]): Role["serverTools"] {
  const isToolList = (tools: unknown) =>
    isStringArray(tools) && tools.length > 0 && tools.every((tool) => tool !== "");
  const isServerToolsMapping = isRecord(value) && Object.values(value).every(isToolList);
  if (!isServerToolsMapping) {
    issues.push("serverTools: must map tool server names to non-empty lists of tool names");
    return {};
  }
  return value as Record<string, string[]>;
}

function readSkills(value: unknown, directory: string, issues: string[]): Role["skills"] {
  if (!isStringArray(value)) {
    issues.push("skills: must be a list of paths");
    return [];
  }
  return value.map((skill) => {
    const path = resolvePath(directory, skill);
    return { name: basename(path), path };
  });
}

async function readContextFiles(
  value: unknown,
  listField: string,
  directory: string,
  issues: string[],
): Promise<ContextFile[]> {
  if (!isStringArray(value)) {
    issues.push(`${listField}: must be a list of \`role:<path>\` or \`workspace:<path>\` entries`);
    return [];
  }
  const contextFiles: ContextFile[] = [];
  for (const [index, entry] of value.entries()) {
    const field = `${listField}[${index}]`;
    if (entry.startsWith("workspace:")) {
      contextFiles.push({ root: "workspace", path: entry.slice("workspace:".length) });
      continue;
    }
    if (!entry.startsWith("role:")) {
      issues.push(`${field}: "${entry}" must start with \`role:\` or \`workspace:\``);
      continue;
    }
    const path = resolvePath(directory, entry.slice("role:".length));
    try {
      await readFile(path);
      contextFiles.push({ root: "role", path });
    } catch (error) {
      issues.push(`${field}: cannot read ${path}: ${errorMessage(error)}`);
    }
  }
  return contextFiles;
}

function readDefaults(value: unknown, issues: string[]): Defaults | null {
  if (!isRecord(value)) {
    issues.push("defaults: required, must be a mapping with `harness` and `model`");
    return null;
  }
  const issueCountBefore = issues.length;
  reportUnknownFields(value, DEFAULTS_FIELDS, "defaults.", issues);
  const { harness, model, thinking } = value;
  if (typeof harness !== "string" || harness === "") issues.push("defaults.harness: required, must be a non-empty string");
  if (typeof model !== "string" || model === "") issues.push("defaults.model: required, must be a non-empty string");
  const isThinkingValid = thinking === undefined || isThinkingLevel(thinking);
  if (!isThinkingValid) {
    issues.push(`defaults.thinking: must be one of ${Object.keys(THINKING_LEVELS).join(", ")}`);
  }
  if (issues.length > issueCountBefore) return null;
  const defaults: Defaults = { harness: harness as HarnessId, model: model as ModelId };
  return isThinkingLevel(thinking) ? { ...defaults, thinking } : defaults;
}

async function readHandoffSchema(value: unknown, directory: string, issues: string[]): Promise<JsonSchema | null> {
  if (value === undefined || value === null) return null;
  if (isRecord(value)) return value as JsonSchema;
  if (typeof value !== "string") {
    issues.push("handoff: must be a JSON Schema object or the path of a JSON file holding one");
    return null;
  }
  const path = resolvePath(directory, value);
  let schema: unknown;
  try {
    schema = JSON.parse(await readFile(path, "utf8"));
  } catch (error) {
    issues.push(`handoff: cannot read a JSON schema from ${path}: ${errorMessage(error)}`);
    return null;
  }
  if (!isRecord(schema)) {
    issues.push(`handoff: ${path} must hold a JSON object`);
    return null;
  }
  return schema as JsonSchema;
}

async function readHarnessBlocks(value: unknown, directory: string, issues: string[]): Promise<HarnessBlocks> {
  if (!isRecord(value)) {
    issues.push("harness: must map harness ids to their extras");
    return { harnessExtras: {}, harnessContextFiles: {} };
  }
  const harnessExtras: Record<string, Json> = {};
  const harnessContextFiles: Record<string, ContextFile[]> = {};
  for (const [harnessId, block] of Object.entries(value)) {
    const field = `harness.${harnessId}`;
    // YAML yields JSON-compatible values only (dates stay strings).
    if (!isRecord(block)) {
      harnessExtras[harnessId] = block as Json;
      continue;
    }
    const { [HARNESS_CONTEXT_FILES_FIELD]: contextFiles, ...extras } = block;
    if (contextFiles !== undefined) {
      const listField = `${field}.${HARNESS_CONTEXT_FILES_FIELD}`;
      harnessContextFiles[harnessId] = await readContextFiles(contextFiles, listField, directory, issues);
    }
    if (extras.agentDirEntries !== undefined) checkAgentDirEntries(extras.agentDirEntries, field, issues);
    if (extras.agentDirCopies !== undefined) {
      checkAgentDirCopies(extras.agentDirCopies, extras.agentDirEntries, field, issues);
    }
    if (extras.settingsKeys !== undefined) checkSettingsKeys(extras.settingsKeys, field, issues);
    if (Object.keys(extras).length > 0) harnessExtras[harnessId] = extras as Record<string, Json>;
  }
  return { harnessExtras, harnessContextFiles };
}

function checkAgentDirEntries(value: unknown, harnessField: string, issues: string[]): void {
  const field = `${harnessField}.agentDirEntries`;
  if (!isStringArray(value)) {
    issues.push(`${field}: must be a list of paths relative to the Pi agent dir`);
    return;
  }
  value.forEach((entry, index) => {
    const issue = agentDirEntryIssue(entry);
    if (issue !== null) issues.push(`${field}[${index}]: "${entry}" ${issue}`);
  });
}

function checkAgentDirCopies(value: unknown, agentDirEntries: unknown, harnessField: string, issues: string[]): void {
  const field = `${harnessField}.agentDirCopies`;
  if (!isStringArray(value)) {
    issues.push(`${field}: must be a list of paths relative to the Pi agent dir`);
    return;
  }
  const linkedEntries = isStringArray(agentDirEntries) ? agentDirEntries : [];
  value.forEach((path, index) => {
    const entryField = `${field}[${index}]`;
    const issue = agentDirFileIssue(path);
    if (issue !== null) issues.push(`${entryField}: "${path}" ${issue}`);
    const overlappingEntry = overlappingAgentDirEntry(path, linkedEntries);
    if (overlappingEntry !== null) {
      issues.push(`${entryField}: "${path}" overlaps agentDirEntries entry "${overlappingEntry}"`);
    }
  });
}

function checkSettingsKeys(value: unknown, harnessField: string, issues: string[]): void {
  const isSettingsKeyList = isStringArray(value) && value.every((key) => key !== "");
  if (!isSettingsKeyList) issues.push(`${harnessField}.settingsKeys: must be a list of non-empty strings`);
}

function reportUnknownFields(value: Record<string, unknown>, knownFields: string[], prefix: string, issues: string[]) {
  for (const key of Object.keys(value)) {
    if (!knownFields.includes(key)) issues.push(`${prefix}${key}: unknown field`);
  }
}

function resolvePath(directory: string, path: string): string {
  return resolve(directory, expandHome(path));
}

function expandHome(path: string): string {
  if (path === "~") return homedir();
  if (path.startsWith("~/")) return join(homedir(), path.slice(2));
  return path;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isStringRecord(value: unknown): value is Record<string, string> {
  return isRecord(value) && Object.values(value).every((item) => typeof item === "string");
}

function isBuiltinTool(value: string): value is BuiltinTool {
  return Object.hasOwn(BUILTIN_TOOLS, value);
}

function isThinkingLevel(value: unknown): value is ThinkingLevel {
  return typeof value === "string" && Object.hasOwn(THINKING_LEVELS, value);
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
