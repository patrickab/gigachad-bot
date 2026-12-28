// Reads and checks place files and role files. All problems of one file come in one error, each naming its field.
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
import { readFrontmatter } from "./frontmatter";
import type { ContextFileRef, PlaceLayer } from "./layer";
import { PlaceError, type PlaceHide, type PlaceSource } from "./types";
import { isFilledString, isPlainObject } from "../values";

const ROLE_FILE_SUFFIX = ".role.md";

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

type Defaults = Role["defaults"];
type HarnessBlocks = Pick<PlaceLayer, "harnessExtras" | "harnessContextFiles">;
type InvalidFileError = (issues: string[]) => Error;
type SharedFields = Omit<PlaceLayer, "source" | keyof Defaults>;
type FindingCategories = NonNullable<Role["categoriesFindingsAdditional"]>;

/** A role file read on its own, before its chain is followed. */
type RoleFile = {
  layer: PlaceLayer;
  path: string;
  name: string;
  handoffSchema: JsonSchema | null;
  categoriesFindingsAdditional?: FindingCategories;
  /** Absolute path of the base role. */
  include?: string;
  text: string;
};

export type RoleChain = {
  /** One layer per role file, base first; the last is the role asked for. */
  layers: PlaceLayer[];
  /** `name` and `path` of the role asked for. */
  name: string;
  path: string;
  /** The one nearest to the role asked for. */
  handoffSchema: JsonSchema | null;
  /** Those of all files. */
  categoriesFindingsAdditional?: FindingCategories;
  /** Each file's text as read, in the order of `layers`. */
  texts: string[];
};

/** Relative paths in `text` start at the folder of `source.path`. Rejects `PlaceError` `invalid`. */
export async function parsePlaceFile(
  text: string,
  source: Extract<PlaceSource, { place: "global" | "project" }>,
): Promise<PlaceLayer> {
  const invalid: InvalidFileError = (issues) => new PlaceError("invalid", source.path, issues);
  const { fields: frontmatter, body } = readFrontmatter(text, invalid);
  const directory = dirname(source.path);
  const issues: string[] = [];

  reportUnknownFields(frontmatter, PLACE_FILE_FIELDS, "", issues);
  const role = readFilePath(frontmatter.role, "role", directory, issues);
  const defaults = readPartialDefaults(frontmatter.defaults, issues);
  const fields = await readSharedFields(frontmatter, body, directory, issues);

  if (issues.length > 0) throw invalid(issues);
  return { source, ...(role === undefined ? {} : { role }), ...defaults, ...fields };
}

/**
 * A role file and the base roles it includes. Rejects `RoleError`, also for an include cycle.
 * `readText` replaces reading role files from disk and answers null for a missing one; files they refer to are always
 * read from disk.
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

/** Throws `RoleError` for a name that two files set. */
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
  const { fields: frontmatter, body } = readFrontmatter(text, invalid);
  const directory = dirname(path);
  const issues: string[] = [];

  reportUnknownFields(frontmatter, ROLE_FILE_FIELDS, "", issues);
  const name = readName(frontmatter.name, path, issues);
  const hasInclude = frontmatter.include !== undefined && frontmatter.include !== null;
  const include = readFilePath(frontmatter.include, "include", directory, issues);
  const handoffSchema = await readHandoffSchema(frontmatter.handoff, directory, issues);
  const categories = readFindingCategories(frontmatter[CATEGORIES_FIELD], issues);
  const readDefaults = hasInclude ? readPartialDefaults : readRequiredDefaults;
  const defaults = readDefaults(frontmatter.defaults, issues);
  const fields = await readSharedFields(frontmatter, body, directory, issues);

  if (issues.length > 0) throw invalid(issues);
  const layer: PlaceLayer = { source: { place: "role", path, name }, ...defaults, ...fields };
  const roleFile: RoleFile = { layer, path, name, handoffSchema, categoriesFindingsAdditional: categories, text };
  return include === undefined ? roleFile : { ...roleFile, include };
}

/** The fields role files and place files have in common, except `defaults`. */
async function readSharedFields(
  frontmatter: Record<string, unknown>,
  body: string,
  directory: string,
  issues: string[],
): Promise<SharedFields> {
  const tools = readTools(frontmatter.tools ?? [], issues);
  const mcpServers = readMcpServers(frontmatter.mcpServers ?? [], issues);
  const serverTools = readServerTools(frontmatter.serverTools ?? {}, issues);
  const skills = readSkills(frontmatter.skills ?? [], directory, issues);
  const contextFiles = await readContextFiles(frontmatter.contextFiles ?? [], "contextFiles", directory, issues);
  const { harnessExtras, harnessContextFiles } = await readHarnessBlocks(frontmatter.harness ?? {}, directory, issues);
  const hide = readHide(frontmatter.hide, directory, issues);
  const worktree = readWorktree(frontmatter.worktree, issues);
  const systemPrompt = body === "" ? {} : { systemPrompt: body };
  return {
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
  const categories: Record<string, string> = {};
  for (const [name, sentence] of Object.entries(value)) {
    if (!isFilledString(name)) issues.push(`${CATEGORIES_FIELD}: a category name is blank`);
    if (isFilledString(sentence)) categories[name] = sentence;
    else issues.push(`${CATEGORIES_FIELD}.${name}: must be a sentence that is not blank`);
  }
  return categories;
}

function readWorktree(value: unknown, issues: string[]): Pick<PlaceLayer, "worktree"> {
  if (value === undefined || value === null) return {};
  if (typeof value === "boolean") return { worktree: value };
  issues.push("worktree: must be true or false");
  return {};
}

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

function readContextFileEntry(entry: string, field: string, directory: string, issues: string[]): ContextFileRef | null {
  if (entry.startsWith("workspace:")) return { root: "workspace", path: entry.slice("workspace:".length) };
  if (entry.startsWith("role:")) return { root: "role", path: resolvePath(directory, entry.slice("role:".length)) };
  issues.push(`${field}: "${entry}" must start with \`role:\` or \`workspace:\``);
  return null;
}

function readRequiredDefaults(value: unknown, issues: string[]): Partial<Defaults> {
  if (!isPlainObject(value)) {
    issues.push("defaults: required, must be a mapping with `harness` and `model`");
    return {};
  }
  for (const field of ["harness", "model"]) {
    if (!isNonEmptyString(value[field])) issues.push(`defaults.${field}: required, must be a non-empty string`);
  }
  return readDefaultsFields(value, issues);
}

function readPartialDefaults(value: unknown, issues: string[]): Partial<Defaults> {
  if (value === undefined || value === null) return {};
  if (!isPlainObject(value)) {
    issues.push("defaults: must be a mapping");
    return {};
  }
  for (const field of ["harness", "model"]) {
    const isValid = value[field] === undefined || value[field] === null || isNonEmptyString(value[field]);
    if (!isValid) issues.push(`defaults.${field}: must be a non-empty string`);
  }
  return readDefaultsFields(value, issues);
}

/** The valid ones of the fields; reports an unknown field and a wrong `thinking`. */
function readDefaultsFields(value: Record<string, unknown>, issues: string[]): Partial<Defaults> {
  reportUnknownFields(value, DEFAULTS_FIELDS, "defaults.", issues);
  const { harness, model, thinking } = value;
  if (thinking !== undefined && !isThinkingLevel(thinking)) {
    issues.push(`defaults.thinking: must be one of ${Object.keys(THINKING_LEVELS).join(", ")}`);
  }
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
    readAgentDirCopies(extras, field, issues);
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

/** The `agentDirCopies` of a harness's extras; `extrasField` names the extras in an issue. */
export function readAgentDirCopies(extras: Record<string, unknown>, extrasField: string, issues: string[]): string[] {
  const { agentDirCopies, agentDirEntries } = extras;
  if (agentDirCopies === undefined) return [];
  const field = `${extrasField}.agentDirCopies`;
  if (!isStringArray(agentDirCopies)) {
    issues.push(`${field}: must be a list of paths relative to the Pi agent dir`);
    return [];
  }
  const linkedEntries = isStringArray(agentDirEntries) ? agentDirEntries : [];
  agentDirCopies.forEach((path, index) => {
    const entryField = `${field}[${index}]`;
    const issue = agentDirFileIssue(path);
    if (issue !== null) issues.push(`${entryField}: "${path}" ${issue}`);
    const overlappingEntry = overlappingAgentDirEntry(path, linkedEntries);
    if (overlappingEntry !== null) {
      issues.push(`${entryField}: "${path}" overlaps agentDirEntries entry "${overlappingEntry}"`);
    }
  });
  return agentDirCopies;
}

function checkSettingsKeys(value: unknown, harnessField: string, issues: string[]): void {
  const isSettingsKeyList = isStringArray(value) && value.every((key) => key !== "");
  if (!isSettingsKeyList) issues.push(`${harnessField}.settingsKeys: must be a list of non-empty strings`);
}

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
