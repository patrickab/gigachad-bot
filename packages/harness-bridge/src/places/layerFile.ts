// Place files and role files read into `PlaceLayer` values (contract `places-internals`, format of contract `places`).
// The one home of the frontmatter field readers: `loadRole` reads role files through `readRoleChain`, `resolvePlace`
// reads place files through `parsePlaceFile`, so one rule validates a field in both.
// Invariants:
// - every problem of one file lands in one error (`RoleError` for a role file, `PlaceError` for a place file), each
//   issue starting with its field path; only a missing or unreadable file, a missing or non-mapping frontmatter and
//   bad YAML stop the check early (a place file's empty frontmatter is an empty mapping)
// - relative paths resolve against the file's folder, a leading `~` against the home directory; `workspace:` context
//   files stay relative; `hide.contextFiles` becomes absolute paths or `workspace:<relative path>`
// - a field left out or written empty takes its default; an empty body sets no system prompt
// - `worktree` is a top-level boolean of both file kinds, outside `defaults` and not hideable
// - `categories_findings_additional` is a key of role files only: names to sentences, added up over the chain, a name
//   in two of its files refused; it is checked here and given no meaning
// - a role file without `include` must set `defaults.harness` and `defaults.model` (messages as `loadRole` always gave);
//   with `include` its `defaults` are optional and partial; the chain's base has no `include`, so a chain always sets both
// - `readText` replaces only the reads of role files; referenced files (`role:` context files, a `handoff` file) are
//   always checked on disk
// - a `harness.<id>` mapping: its `contextFiles` is that harness's own list, the remaining keys its extras (none left:
//   no extras); `agentDirEntries`, `agentDirCopies` and `settingsKeys` are validated where they appear; a non-mapping
//   value stays opaque extras
// Works with `layer.ts` (the layer shape), `types.ts` (`PlaceError`), `../roles/role` (`Role`, `RoleError`) and
// `../contract` (tool and thinking-level types, the agent-dir entry and copy rules). `../agents/` shares the
// thinking levels and the frontmatter split.
// - an agent file's `---` lines may end in spaces or tabs, those of place and role files may not
import { readFile } from "node:fs/promises";
import { basename, dirname, resolve } from "node:path";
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
import { RoleError, type Role } from "../roles/role";
import { expandHome } from "./expandHome";
import type { ContextFileRef, PlaceLayer } from "./layer";
import { PlaceError, type PlaceHide, type PlaceSource } from "./types";
import { isPlainObject } from "../values";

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
export const THINKING_LEVELS: Record<ThinkingLevel, true> = {
  off: true,
  minimal: true,
  low: true,
  medium: true,
  high: true,
  xhigh: true,
  max: true,
};

const SHARED_FIELDS = ["worktree", "tools", "mcpServers", "serverTools", "skills", "contextFiles", "defaults", "harness", "hide"];
const CATEGORIES_FIELD = "categories_findings_additional";
const ROLE_FILE_FIELDS = ["name", "handoff", "include", CATEGORIES_FIELD, ...SHARED_FIELDS];
const PLACE_FILE_FIELDS = ["role", ...SHARED_FIELDS];
const DEFAULTS_FIELDS = ["harness", "model", "thinking"];
const HIDE_FIELDS = ["tools", "mcpServers", "serverTools", "skills", "contextFiles", "harness"];
const HIDE_NAME_LISTS = ["tools", "mcpServers", "skills"] as const;
const COMMAND_SERVER_FIELDS = ["name", "command", "args", "env"];
const URL_SERVER_FIELDS = ["name", "url", "headers"];
const HARNESS_CONTEXT_FILES_FIELD = "contextFiles";

type FileKind = "role" | "place" | "agent";
type Defaults = Role["defaults"];
type HarnessBlocks = Pick<PlaceLayer, "harnessExtras" | "harnessContextFiles">;
/** The error a file's issues are thrown as. */
type InvalidFileError = (issues: string[]) => Error;
type LayerFields = Omit<PlaceLayer, "source">;
type FindingCategories = NonNullable<Role["categoriesFindingsAdditional"]>;

/** A role file read on its own, before its chain is followed. */
type RoleFile = {
  layer: PlaceLayer;
  path: string;
  name: string;
  handoffSchema: JsonSchema | null;
  categoriesFindingsAdditional?: FindingCategories;
  /** Absolute path of the base role, when the file has `include`. */
  include?: string;
  text: string;
};

export type RoleChain = {
  /** One layer per role file, base first; the last is the role asked for. `source`: `{ place: "role", path, name }` of its file. */
  layers: PlaceLayer[];
  /** Of the role asked for. */
  name: string;
  path: string;
  /** The nearest `handoff` of the chain. */
  handoffSchema: JsonSchema | null;
  /** Those of all files of the chain; absent when none sets any. */
  categoriesFindingsAdditional?: FindingCategories;
  /** Each file's text as read, in the order of `layers`: the bytes the config version hashes. */
  texts: string[];
};

/** Parse a place file's text; relative paths resolve against the folder of `source.path`. Throws `PlaceError` `invalid` (path: `source.path`). */
export async function parsePlaceFile(
  text: string,
  source: Extract<PlaceSource, { place: "global" | "project" }>,
): Promise<PlaceLayer> {
  const invalid: InvalidFileError = (issues) => new PlaceError("invalid", source.path, issues);
  const { frontmatter, body } = splitFrontmatter(text, "place", invalid);
  const directory = dirname(source.path);
  const issues: string[] = [];

  reportUnknownFields(frontmatter, PLACE_FILE_FIELDS, "", issues);
  const role = readFilePath(frontmatter.role, "role", directory, issues);
  const fields = await readLayerFields(frontmatter, body, directory, false, issues);

  if (issues.length > 0) throw invalid(issues);
  return role === undefined ? { source, ...fields } : { source, role, ...fields };
}

/**
 * Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers
 * `null` for a missing file. Throws `RoleError`: `not_found` (path: the missing file), `invalid` (a file's problems,
 * an include cycle, a chain that sets no `defaults.harness` or `defaults.model`).
 */
export async function readRoleChain(
  path: string,
  readText: (absolutePath: string) => Promise<string | null> = readTextFromDisk,
): Promise<RoleChain> {
  const askedPath = resolve(expandHome(path));
  const filesChildFirst: RoleFile[] = [];
  let nextPath: string | undefined = askedPath;

  while (nextPath !== undefined) {
    const includingFile = filesChildFirst.at(-1);
    throwOnIncludeCycle(filesChildFirst, nextPath);
    const text = await readText(nextPath);
    if (text === null) {
      const includedBy = includingFile === undefined ? "" : ` (included by ${includingFile.path})`;
      throw new RoleError("not_found", nextPath, [`role file does not exist${includedBy}`]);
    }
    const roleFile = await parseRoleFile(text, nextPath);
    filesChildFirst.push(roleFile);
    nextPath = roleFile.include;
  }

  const files = filesChildFirst.toReversed();
  const layers = files.map((file) => file.layer);
  const askedFile = filesChildFirst[0]!;
  const nearestHandoff = filesChildFirst.find((file) => file.handoffSchema !== null);
  const categories = addUpFindingCategories(files);
  return {
    ...(categories === undefined ? {} : { categoriesFindingsAdditional: categories }),
    layers,
    name: askedFile.name,
    path: askedPath,
    handoffSchema: nearestHandoff?.handoffSchema ?? null,
    texts: files.map((file) => file.text),
  };
}

/**
 * Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one.
 * Name, path and handoff are the chain's; defaults are the nearest of the chain; `worktree` is the layer's.
 */
export function roleFromChain<H = unknown>(chain: RoleChain, layer: PlaceLayer): Role<H> {
  const defaults = nearestDefaults(chain.layers);
  if (defaults === null) throw new Error(`Role chain of ${chain.path} sets no defaults.harness or defaults.model`);
  const role: Role<H> = {
    name: chain.name,
    path: chain.path,
    defaults,
    hasHandoff: chain.handoffSchema !== null,
    systemPrompt: layer.systemPrompt ?? "",
    tools: layer.tools,
    mcpServers: layer.mcpServers,
    skills: layer.skills,
    contextFiles: layer.contextFiles,
    handoffSchema: chain.handoffSchema,
    harnessExtras: layer.harnessExtras,
    harnessContextFiles: layer.harnessContextFiles,
    serverTools: layer.serverTools,
  };
  const worktree = layer.worktree === undefined ? {} : { worktree: layer.worktree };
  const { categoriesFindingsAdditional } = chain;
  const categories = categoriesFindingsAdditional === undefined ? {} : { categoriesFindingsAdditional };
  const hidesAnything = Object.keys(layer.hide).length > 0;
  const hide = hidesAnything ? { hide: layer.hide } : {};
  return { ...role, ...worktree, ...categories, ...hide };
}

async function readTextFromDisk(absolutePath: string): Promise<string | null> {
  try {
    return await readFile(absolutePath, "utf8");
  } catch (error) {
    const isMissing = (error as NodeJS.ErrnoException).code === "ENOENT";
    if (isMissing) return null;
    throw new RoleError("invalid", absolutePath, [`role file cannot be read: ${errorMessage(error)}`]);
  }
}

function throwOnIncludeCycle(filesChildFirst: RoleFile[], nextPath: string): void {
  const readPaths = filesChildFirst.map((file) => file.path);
  const cycleStart = readPaths.indexOf(nextPath);
  if (cycleStart === -1) return;
  const cycle = [...readPaths.slice(cycleStart), nextPath].join(" -> ");
  throw new RoleError("invalid", readPaths.at(-1)!, [`include: the include chain forms a cycle: ${cycle}`]);
}

/** The categories of a chain's files (base first) as one map. Throws `RoleError` at the file that repeats a name. */
function addUpFindingCategories(files: RoleFile[]): FindingCategories | undefined {
  const pathByName = new Map<string, string>();
  const entries: [string, string][] = [];
  for (const file of files) {
    for (const [name, sentence] of Object.entries(file.categoriesFindingsAdditional ?? {})) {
      const earlierPath = pathByName.get(name);
      if (earlierPath !== undefined) {
        const issue = `${CATEGORIES_FIELD}.${name}: already set by the included role file ${earlierPath}`;
        throw new RoleError("invalid", file.path, [issue]);
      }
      pathByName.set(name, file.path);
      entries.push([name, sentence]);
    }
  }
  return entries.length === 0 ? undefined : Object.fromEntries(entries);
}

async function parseRoleFile(text: string, path: string): Promise<RoleFile> {
  const invalid: InvalidFileError = (issues) => new RoleError("invalid", path, issues);
  const { frontmatter, body } = splitFrontmatter(text, "role", invalid);
  const directory = dirname(path);
  const issues: string[] = [];

  reportUnknownFields(frontmatter, ROLE_FILE_FIELDS, "", issues);
  const name = readName(frontmatter.name, path, issues);
  const hasInclude = frontmatter.include !== undefined && frontmatter.include !== null;
  const include = readFilePath(frontmatter.include, "include", directory, issues);
  const handoffSchema = await readHandoffSchema(frontmatter.handoff, directory, issues);
  const categories = readFindingCategories(frontmatter[CATEGORIES_FIELD], issues);
  const fields = await readLayerFields(frontmatter, body, directory, !hasInclude, issues);

  if (issues.length > 0) throw invalid(issues);
  const layer: PlaceLayer = { source: { place: "role", path, name }, ...fields };
  const roleFile: RoleFile = { layer, path, name, handoffSchema, categoriesFindingsAdditional: categories, text };
  return include === undefined ? roleFile : { ...roleFile, include };
}

/** The fields role files and place files share. */
async function readLayerFields(
  frontmatter: Record<string, unknown>,
  body: string,
  directory: string,
  areDefaultsRequired: boolean,
  issues: string[],
): Promise<LayerFields> {
  const tools = readTools(frontmatter.tools ?? [], issues);
  const mcpServers = readMcpServers(frontmatter.mcpServers ?? [], issues);
  const serverTools = readServerTools(frontmatter.serverTools ?? {}, issues);
  const skills = readSkills(frontmatter.skills ?? [], directory, issues);
  const contextFiles = await readContextFiles(frontmatter.contextFiles ?? [], "contextFiles", directory, issues);
  const defaults = readDefaults(frontmatter.defaults, areDefaultsRequired, issues);
  const { harnessExtras, harnessContextFiles } = await readHarnessBlocks(frontmatter.harness ?? {}, directory, issues);
  const hide = readHide(frontmatter.hide, directory, issues);
  const worktree = readWorktree(frontmatter.worktree, issues);
  const systemPrompt = body === "" ? {} : { systemPrompt: body };
  return {
    ...defaults,
    ...worktree,
    ...systemPrompt,
    tools,
    mcpServers,
    serverTools,
    skills,
    contextFiles,
    harnessContextFiles,
    harnessExtras,
    hide,
  };
}

/** Split the file into its parsed frontmatter and the body without leading and trailing blank lines. */
export function splitFrontmatter(
  text: string,
  kind: FileKind,
  invalid: InvalidFileError,
): { frontmatter: Record<string, unknown>; body: string } {
  const lines = text.split(/\r?\n/);
  const lineEnd = kind === "agent" ? /[ \t\r]+$/ : /\r$/;
  const isDelimiter = (line: string) => line.replace(lineEnd, "") === FRONTMATTER_DELIMITER;
  const closingIndex = lines.findIndex((line, index) => index > 0 && isDelimiter(line));
  const hasFrontmatter = lines.length > 0 && isDelimiter(lines[0]!) && closingIndex !== -1;
  if (!hasFrontmatter) {
    throw invalid(["frontmatter: the file must start with a `---` line and close it with another"]);
  }

  let frontmatter: unknown;
  try {
    frontmatter = Bun.YAML.parse(lines.slice(1, closingIndex).join("\n"));
  } catch (error) {
    throw invalid([`frontmatter: invalid YAML: ${errorMessage(error)}`]);
  }
  const isEmptyPlaceFrontmatter = kind === "place" && (frontmatter === null || frontmatter === undefined);
  if (isEmptyPlaceFrontmatter) frontmatter = {};
  if (!isPlainObject(frontmatter)) throw invalid(["frontmatter: must be a YAML mapping"]);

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

function readFindingCategories(value: unknown, issues: string[]): FindingCategories | undefined {
  if (value === undefined || value === null) return undefined;
  const isNonEmptyMapping = isPlainObject(value) && Object.keys(value).length > 0;
  if (!isNonEmptyMapping) {
    issues.push(`${CATEGORIES_FIELD}: must map at least one category name to a sentence`);
    return undefined;
  }
  for (const [name, sentence] of Object.entries(value)) {
    if (isBlankText(name)) issues.push(`${CATEGORIES_FIELD}: a category name is blank`);
    const isSentence = typeof sentence === "string" && !isBlankText(sentence);
    if (!isSentence) issues.push(`${CATEGORIES_FIELD}.${name}: must be a sentence that is not blank`);
  }
  // A bad entry is in `issues`, so the file is refused and this value never used.
  return value as FindingCategories;
}

function readWorktree(value: unknown, issues: string[]): Pick<PlaceLayer, "worktree"> {
  if (value === undefined || value === null) return {};
  if (typeof value === "boolean") return { worktree: value };
  issues.push("worktree: must be true or false");
  return {};
}

/** A role file path (`include`, `role`), resolved; absent when left out. */
function readFilePath(value: unknown, field: string, directory: string, issues: string[]): string | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "string" || value === "") {
    issues.push(`${field}: must be the path of a role file`);
    return undefined;
  }
  return resolvePath(directory, value);
}

export function readTools(value: unknown, issues: string[]): BuiltinTool[] {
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
  if (!isPlainObject(value)) {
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

function readServerTools(value: unknown, issues: string[]): PlaceLayer["serverTools"] {
  const isToolList = (tools: unknown) =>
    isStringArray(tools) && tools.length > 0 && tools.every((tool) => tool !== "");
  const isServerToolsMapping = isPlainObject(value) && Object.values(value).every(isToolList);
  if (!isServerToolsMapping) {
    issues.push("serverTools: must map tool server names to non-empty lists of tool names");
    return {};
  }
  return value as Record<string, string[]>;
}

function readSkills(value: unknown, directory: string, issues: string[]): PlaceLayer["skills"] {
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
): Promise<ContextFileRef[]> {
  if (!isStringArray(value)) {
    issues.push(`${listField}: must be a list of \`role:<path>\` or \`workspace:<path>\` entries`);
    return [];
  }
  const contextFiles: ContextFileRef[] = [];
  for (const [index, entry] of value.entries()) {
    const field = `${listField}[${index}]`;
    const reference = readContextFileEntry(entry, field, directory, issues);
    if (reference === null) continue;
    if (reference.root === "workspace") {
      contextFiles.push(reference);
      continue;
    }
    try {
      await readFile(reference.path);
      contextFiles.push(reference);
    } catch (error) {
      issues.push(`${field}: cannot read ${reference.path}: ${errorMessage(error)}`);
    }
  }
  return contextFiles;
}

/** A `role:` or `workspace:` entry, its `role:` path resolved; nothing is read. */
function readContextFileEntry(entry: string, field: string, directory: string, issues: string[]): ContextFileRef | null {
  if (entry.startsWith("workspace:")) return { root: "workspace", path: entry.slice("workspace:".length) };
  if (entry.startsWith("role:")) return { root: "role", path: resolvePath(directory, entry.slice("role:".length)) };
  issues.push(`${field}: "${entry}" must start with \`role:\` or \`workspace:\``);
  return null;
}

/** Required: as role files without `include` always read it. Otherwise optional and partial. */
function readDefaults(value: unknown, isRequired: boolean, issues: string[]): Partial<Defaults> {
  const isLeftOut = value === undefined || value === null;
  if (isLeftOut && !isRequired) return {};
  if (!isPlainObject(value)) {
    issues.push(isRequired ? "defaults: required, must be a mapping with `harness` and `model`" : "defaults: must be a mapping");
    return {};
  }
  const issueCountBefore = issues.length;
  reportUnknownFields(value, DEFAULTS_FIELDS, "defaults.", issues);
  const { harness, model, thinking } = value;
  const requiredPrefix = isRequired ? "required, " : "";
  const isHarnessChecked = isRequired || (harness !== undefined && harness !== null);
  const isModelChecked = isRequired || (model !== undefined && model !== null);
  if (isHarnessChecked && !isNonEmptyString(harness)) {
    issues.push(`defaults.harness: ${requiredPrefix}must be a non-empty string`);
  }
  if (isModelChecked && !isNonEmptyString(model)) issues.push(`defaults.model: ${requiredPrefix}must be a non-empty string`);
  const isThinkingValid = thinking === undefined || isThinkingLevel(thinking);
  if (!isThinkingValid) {
    issues.push(`defaults.thinking: must be one of ${Object.keys(THINKING_LEVELS).join(", ")}`);
  }
  if (issues.length > issueCountBefore) return {};

  const defaults: Partial<Defaults> = {};
  if (isNonEmptyString(harness)) defaults.harness = harness as HarnessId;
  if (isNonEmptyString(model)) defaults.model = model as ModelId;
  if (isThinkingLevel(thinking)) defaults.thinking = thinking;
  return defaults;
}

async function readHandoffSchema(value: unknown, directory: string, issues: string[]): Promise<JsonSchema | null> {
  if (value === undefined || value === null) return null;
  if (isPlainObject(value)) return value as JsonSchema;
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
  if (!isPlainObject(schema)) {
    issues.push(`handoff: ${path} must hold a JSON object`);
    return null;
  }
  return schema as JsonSchema;
}

async function readHarnessBlocks(value: unknown, directory: string, issues: string[]): Promise<HarnessBlocks> {
  if (!isPlainObject(value)) {
    issues.push("harness: must map harness ids to their extras");
    return { harnessExtras: {}, harnessContextFiles: {} };
  }
  const harnessExtras: Record<string, Json> = {};
  const harnessContextFiles: Record<string, ContextFileRef[]> = {};
  for (const [harnessId, block] of Object.entries(value)) {
    const field = `harness.${harnessId}`;
    // YAML yields JSON-compatible values only (dates stay strings).
    if (!isPlainObject(block)) {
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

/** What a file hides of lower places: names as written, `contextFiles` resolved, nothing checked on disk. */
function readHide(value: unknown, directory: string, issues: string[]): PlaceHide {
  if (value === undefined || value === null) return {};
  if (!isPlainObject(value)) {
    issues.push("hide: must be a mapping");
    return {};
  }
  reportUnknownFields(value, HIDE_FIELDS, "hide.", issues);
  const hide: PlaceHide = {};
  for (const field of HIDE_NAME_LISTS) {
    const names = value[field];
    if (names === undefined || names === null) continue;
    if (isStringArray(names)) hide[field] = names;
    else issues.push(`hide.${field}: must be a list of names`);
  }
  if (value.serverTools !== undefined && value.serverTools !== null) {
    const isServerToolsMapping =
      isPlainObject(value.serverTools) && Object.values(value.serverTools).every(isStringArray);
    if (isServerToolsMapping) hide.serverTools = value.serverTools as Record<string, string[]>;
    else issues.push("hide.serverTools: must map tool server names to lists of tool names");
  }
  if (value.contextFiles !== undefined && value.contextFiles !== null) {
    hide.contextFiles = readHiddenContextFiles(value.contextFiles, directory, issues);
  }
  if (value.harness !== undefined && value.harness !== null) {
    const isExtrasListsMapping = (block: unknown) => isPlainObject(block) && Object.values(block).every(isStringArray);
    const isHarnessMapping = isPlainObject(value.harness) && Object.values(value.harness).every(isExtrasListsMapping);
    if (isHarnessMapping) hide.harness = value.harness as NonNullable<PlaceHide["harness"]>;
    else issues.push("hide.harness: must map harness ids to mappings of extras list keys to lists of items");
  }
  return hide;
}

/** Absolute paths for `role:` entries, `workspace:<relative path>` kept. */
function readHiddenContextFiles(value: unknown, directory: string, issues: string[]): string[] {
  if (!isStringArray(value)) {
    issues.push("hide.contextFiles: must be a list of `role:<path>` or `workspace:<path>` entries");
    return [];
  }
  return value.flatMap((entry, index) => {
    const reference = readContextFileEntry(entry, `hide.contextFiles[${index}]`, directory, issues);
    if (reference === null) return [];
    return reference.root === "role" ? [reference.path] : [`workspace:${reference.path}`];
  });
}

/** Nearest wins along the chain (base first); `null` when harness or model is unset. */
function nearestDefaults(layers: PlaceLayer[]): Defaults | null {
  const nearestFirst = layers.toReversed();
  const harness = nearestFirst.find((layer) => layer.harness !== undefined)?.harness;
  const model = nearestFirst.find((layer) => layer.model !== undefined)?.model;
  const thinking = nearestFirst.find((layer) => layer.thinking !== undefined)?.thinking;
  if (harness === undefined || model === undefined) return null;
  return thinking === undefined ? { harness, model } : { harness, model, thinking };
}

function reportUnknownFields(value: Record<string, unknown>, knownFields: string[], prefix: string, issues: string[]) {
  for (const key of Object.keys(value)) {
    if (!knownFields.includes(key)) issues.push(`${prefix}${key}: unknown field`);
  }
}

function resolvePath(directory: string, path: string): string {
  return resolve(directory, expandHome(path));
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isStringRecord(value: unknown): value is Record<string, string> {
  return isPlainObject(value) && Object.values(value).every((item) => typeof item === "string");
}

function isBlankText(text: string): boolean {
  return text.trim() === "";
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value !== "";
}

function isBuiltinTool(value: string): value is BuiltinTool {
  return Object.hasOwn(BUILTIN_TOOLS, value);
}

export function isThinkingLevel(value: unknown): value is ThinkingLevel {
  return typeof value === "string" && Object.hasOwn(THINKING_LEVELS, value);
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
