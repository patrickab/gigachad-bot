/**
 * A role thread's place (contract thread-config, contract places): resolved by harness-bridge's `resolvePlace` from the
 * global place file, the role file picked by name from the roles folder, the workspace repository's project place file
 * and the thread's deviations, then completed with what harness-bridge leaves to the caller.
 *
 * - Consumes: harness-bridge's `resolvePlace` and `piAgentDir`; `roles/<name>.role.md` under the roles folder;
 *   genai-host's tool server (`../tools/host.ts`, contract gigachad-tool-server) for the resolved `serverTools.gigachad`;
 *   agent-factory's grants (`factoryGrants.ts`, contract thread-supervisor) for its `serverTools.factory`
 * - Provides: `resolveThreadPlace` and `parseDeviations` for the engine bridge (`index.ts`: thread start, import,
 *   `POST /engine/resolve`) and the turn-start refresh (`threadSetup.ts`); `placeSetup` (the definition without grants)
 *   and `grantedAgent` (with them)
 *
 * Invariants:
 * - Every file is read anew on every call: an edit applies to the next resolution without restart
 * - A `PlaceError` or `RoleError` becomes `invalid_input` naming the file and its issues; so do deviations with a key
 *   other than `harness`, `model`, `thinking`, `hide.tools`, `contextFiles` (absolute paths), and a resolved server other than the running one or `factory`
 * - The caller's own completions of the resolved definition: skills folders expanded into their skills; Pi
 *   `extensions` made absolute against the folder of the layer that listed them (provenance `from.path`), since the
 *   fork accepts only absolute paths; `agentDirCopies` replaced by `agentDirFiles`, the listed files of `piAgentDir()`
 *   read anew at every call (a missing path is skipped, any other read failure fails `invalid_input`)
 * - The plugin tools (`../tools/plugins.ts`) are left out unless the workspace's project has a plugin; with one, the
 *   version says so, so the first plugin reaches a running thread with its next turn
 * - The version covers the place and role files, the deviations, that plugin suffix, and a hash of the copied agent dir
 *   files (path and content) and of the expanded skills' paths, whatever order they are listed in on disk. Not covered:
 *   the content of skills, context files and extensions
 * - One grant per server of the resolved `serverTools`, issued last so no earlier failure leaks one: the factory grant
 *   first (the CLI call may fail), then the gigachad one; their MCP entries follow the layers' own `mcpServers`,
 *   gigachad's first. The caller binds them to the new session or revokes them. No `serverTools.factory`, no CLI call
 */
import { access, readdir, readFile, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import {
  EngineError,
  PlaceError,
  piAgentDir,
  resolvePlace,
  RoleError,
  type AgentDefinition,
  type Json,
  type ResolvedPlace,
  type ThreadDeviations,
} from "harness-bridge";
import type { ToolServer } from "harness-bridge/tools";
import { isRecord } from "../json.ts";
import { PLUGIN_TOOLS } from "../tools/plugins.ts";
import { FACTORY_SERVER, type FactoryGrants, type ThreadGrant } from "./factoryGrants.ts";

/** The repository's `roles/` folder. */
export const ROLES_DIRECTORY = resolve(import.meta.dir, "../../../roles");

const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_FILE_SUFFIX = ".role.md";
const SKILL_FILE = "SKILL.md";
const EXTENSIONS_FIELD = "extras.extensions";
const DEVIATION_FIELDS: ReadonlySet<string> = new Set(["harness", "model", "thinking", "hide", "contextFiles"]);
const DEVIATION_TEXT_FIELDS = ["harness", "model", "thinking"] as const;

/** A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role. */
export type Deviations = {
  harness?: string;
  model?: string;
  thinking?: string;
  hide?: { tools?: string[] };
  /** Absolute paths, added to the place's context files. */
  contextFiles?: string[];
};

/** A thread's record in the backend: its role name and deviations. */
export type ThreadConfig = { role: string; deviations: Deviations };

/**
 * Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile`
 * (undefined: harness-bridge's default `~/.config/agents/place.md`; null: no global layer). `hasPlugins` tells whether
 * the workspace's project has a gigachad plugin (undefined: none has).
 */
export type PlaceOptions = {
  rolesDirectory: string;
  globalPlaceFile?: string | null;
  hasPlugins?: (workspace: string) => Promise<boolean>;
};

/** A place's agent definition without server grants, and the tools it lists on genai-host's and agent-factory's servers. */
export type PlaceSetup = { agent: AgentDefinition; gigachadTools?: readonly string[]; factoryTools?: readonly string[] };

/** The place of a thread in `workspace` with role `roleName` and `deviations`. */
export async function resolveThreadPlace(
  workspace: string,
  roleName: unknown,
  deviations: Deviations,
  options: PlaceOptions,
): Promise<ResolvedPlace> {
  const threadDeviations = { ...deviations, role: roleFilePath(roleName, options.rolesDirectory) } as ThreadDeviations;
  try {
    const place = await resolvePlace(workspace, threadDeviations, { globalFile: options.globalPlaceFile });
    return await withPluginTools(await withFilesInVersion(place), workspace, options);
  } catch (error) {
    if (error instanceof PlaceError || error instanceof RoleError) throw new EngineError("invalid_input", error.message);
    throw error;
  }
}

/** `value` checked as deviations; absent is none. */
export function parseDeviations(value: unknown): Deviations {
  if (value === undefined || value === null) return {};
  if (!isRecord(value)) throw new EngineError("invalid_input", "deviations must be an object");
  const unknownField = Object.keys(value).find((field) => !DEVIATION_FIELDS.has(field));
  if (unknownField !== undefined) throw new EngineError("invalid_input", `deviations take no ${unknownField}`);
  const wrongTextField = DEVIATION_TEXT_FIELDS.find((field) => value[field] !== undefined && typeof value[field] !== "string");
  if (wrongTextField !== undefined) throw new EngineError("invalid_input", `deviations.${wrongTextField} must be a string`);
  if (value.hide !== undefined && !isHiddenTools(value.hide)) {
    throw new EngineError("invalid_input", "deviations.hide must be {tools?: string[]}");
  }
  if (value.contextFiles !== undefined && !isAbsolutePathList(value.contextFiles)) {
    throw new EngineError("invalid_input", "deviations.contextFiles must be a list of absolute paths");
  }
  return value as Deviations;
}

function isAbsolutePathList(paths: unknown): boolean {
  return Array.isArray(paths) && paths.every((path) => typeof path === "string" && isAbsolute(path));
}

function isHiddenTools(hide: unknown): boolean {
  if (!isRecord(hide)) return false;
  const hasOnlyTools = Object.keys(hide).every((field) => field === "tools");
  const tools = hide.tools;
  const isToolList = tools === undefined || (Array.isArray(tools) && tools.every((tool) => typeof tool === "string"));
  return hasOnlyTools && isToolList;
}

/** `place` with a version that also changes with the agent dir files it copies and the skills its folders hold. */
async function withFilesInVersion(place: ResolvedPlace): Promise<ResolvedPlace> {
  const { extras, skills } = place.definition;
  const copiedFiles = Object.entries(await agentDirFiles(agentDirCopies(extras)));
  const sortedFiles = copiedFiles.toSorted(([first], [second]) => (first < second ? -1 : 1));
  const sortedSkillPaths = (await expandedSkills(skills)).map((skill) => skill.path).toSorted();
  const filesHash = new Bun.CryptoHasher("sha256").update(JSON.stringify([sortedFiles, sortedSkillPaths])).digest("hex");
  return { ...place, version: `${place.version}+files:${filesHash}` as ResolvedPlace["version"] };
}

/** `place` without the plugin tools unless the project of `workspace` has a plugin, which its version then names. */
async function withPluginTools(place: ResolvedPlace, workspace: string, options: PlaceOptions): Promise<ResolvedPlace> {
  const listsPluginTools = Object.values(place.serverTools).some((tools) => tools.some((tool) => PLUGIN_TOOLS.includes(tool)));
  if (!listsPluginTools) return place;
  const hasPlugins = await options.hasPlugins?.(workspace).catch((error: unknown) => {
    // A backend that does not answer must not keep a thread from starting
    console.error(`genai-host: looking up the plugins of ${workspace} failed: ${error instanceof Error ? error.message : String(error)}`);
    return false;
  });
  if (hasPlugins) return { ...place, version: `${place.version}+plugins` as ResolvedPlace["version"] };
  const serverTools = Object.fromEntries(
    Object.entries(place.serverTools).map(([server, tools]) => [server, tools.filter((tool) => !PLUGIN_TOOLS.includes(tool))]),
  );
  return { ...place, serverTools };
}

function roleFilePath(roleName: unknown, rolesDirectory: string): string {
  const isRoleName = typeof roleName === "string" && ROLE_NAME.test(roleName);
  if (!isRoleName) {
    throw new EngineError("invalid_input", `role must be a name matching ${ROLE_NAME}, got ${JSON.stringify(roleName)}`);
  }
  return join(rolesDirectory, `${roleName}${ROLE_FILE_SUFFIX}`);
}

/** The definition `place` stands for without grants, its server names checked against `toolServer`. */
export async function placeSetup(place: ResolvedPlace, toolServer?: ToolServer): Promise<PlaceSetup> {
  const { definition } = place;
  const extras = definition.extras === undefined ? undefined : await resolvedExtras(definition.extras, place);
  const agent: AgentDefinition = {
    ...definition,
    tools: [...definition.tools],
    mcpServers: [...definition.mcpServers],
    skills: await expandedSkills(definition.skills),
    contextFiles: [...definition.contextFiles],
    ...(extras === undefined ? {} : { extras }),
  };
  return { agent, gigachadTools: gigachadServerTools(place, toolServer), factoryTools: place.serverTools[FACTORY_SERVER] };
}

/** `setup`'s definition with a fresh grant per server it lists, issued for `role`. */
export async function grantedAgent(
  setup: PlaceSetup,
  role: string,
  toolServer: ToolServer | undefined,
  factoryGrants: FactoryGrants,
): Promise<{ agent: AgentDefinition; grants: ThreadGrant[] }> {
  const { gigachadTools, factoryTools } = setup;
  const factoryGrant = factoryTools ? await factoryGrants.issue({ role, tools: factoryTools }) : undefined;
  const gigachadGrant = gigachadTools ? toolServer?.issue({ role, tools: gigachadTools }) : undefined;
  const grants = [gigachadGrant, factoryGrant].filter((grant) => grant !== undefined);
  const mcpServers = [...setup.agent.mcpServers, ...grants.map((grant) => grant.mcpServer)];
  return { agent: { ...setup.agent, mcpServers }, grants };
}

/**
 * The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)
 * replaced by the skills in it: Pi reads such a folder, but Claude takes only folders holding a `SKILL.md`.
 */
export async function expandedSkills(skills: readonly { name: string; path: string }[]): Promise<{ name: string; path: string }[]> {
  const expanded = await Promise.all(
    skills.map(async (skill) => {
      if (await exists(join(skill.path, SKILL_FILE))) return [{ ...skill }];
      const entries = await readdir(skill.path, { withFileTypes: true }).catch(() => undefined);
      // Not a readable folder: passed on as listed, so the harness names the broken path
      if (entries === undefined) return [{ ...skill }];
      const folders = entries.filter((entry) => entry.isDirectory()).map((entry) => join(skill.path, entry.name));
      const found = await Promise.all(folders.map(async (path) => ((await exists(join(path, SKILL_FILE))) ? path : undefined)));
      return found.filter((path) => path !== undefined).map((path) => ({ name: path.split("/").at(-1)!, path }));
    }),
  );
  return expanded.flat();
}

/**
 * The tools the place lists on `toolServer`, undefined when it lists none; a server that is neither `toolServer` nor
 * `factory` fails.
 */
function gigachadServerTools(place: ResolvedPlace, toolServer: ToolServer | undefined): readonly string[] | undefined {
  const serverNames = Object.keys(place.serverTools).filter((name) => name !== FACTORY_SERVER);
  if (serverNames.length === 0) return undefined;
  const unknownServer = serverNames.find((name) => name !== toolServer?.name);
  if (unknownServer !== undefined || !toolServer) {
    const running = toolServer ? `${toolServer.name} and ${FACTORY_SERVER}` : `only ${FACTORY_SERVER}`;
    throw new EngineError("invalid_input", `the place names tool server ${unknownServer}; genai-host serves ${running}`);
  }
  return place.serverTools[toolServer.name];
}

/** `extras` as the harness receives them: `extensions` absolute, `agentDirCopies` replaced by `agentDirFiles`. */
async function resolvedExtras(extras: Json, place: ResolvedPlace): Promise<Json> {
  if (!isRecord(extras)) return extras;
  const { agentDirCopies: copies, ...otherExtras } = extras;
  const resolved: { [key: string]: Json } = { ...(otherExtras as { [key: string]: Json }) };
  if (Array.isArray(extras.extensions)) resolved.extensions = absoluteExtensions(extras.extensions, place);
  if (Array.isArray(copies)) resolved.agentDirFiles = await agentDirFiles(agentDirCopies(extras));
  return resolved;
}

/** The `agentDirCopies` of `extras`; the place file reader has checked that each is a relative path inside the agent dir. */
function agentDirCopies(extras: Json | undefined): readonly string[] {
  const hasCopies = isRecord(extras) && Array.isArray(extras.agentDirCopies);
  return hasCopies ? (extras.agentDirCopies as string[]) : [];
}

/** Each extension path absolute: a relative one against the folder of the layer that listed it. */
function absoluteExtensions(extensions: Json[], place: ResolvedPlace): Json[] {
  return extensions.map((extension) => {
    if (typeof extension !== "string") return extension;
    const path = expandHome(extension);
    if (isAbsolute(path)) return path;
    const listedBy = place.provenance.find((entry) => entry.field === EXTENSIONS_FIELD && entry.item === path && !entry.hiddenBy);
    const layerPath = listedBy && "path" in listedBy.from ? listedBy.from.path : undefined;
    if (layerPath === undefined) throw new EngineError("invalid_input", `extension ${extension} is relative, but no place file listed it`);
    return resolve(dirname(layerPath), path);
  });
}

/** The content of every file `copies` lists in the user's Pi agent dir, keyed by its path relative to it. */
async function agentDirFiles(copies: readonly string[]): Promise<Record<string, string>> {
  const agentDirectory = piAgentDir();
  const files: Record<string, string> = {};
  for (const copy of copies) {
    const listedPath = join(agentDirectory, copy);
    try {
      for (const filePath of await listedFiles(listedPath)) {
        const key = relative(agentDirectory, filePath).split(sep).join("/");
        files[key] = await readFile(filePath, "utf8");
      }
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      throw new EngineError("invalid_input", `agentDirCopies entry ${copy} cannot be copied from ${agentDirectory}: ${reason}`);
    }
  }
  return files;
}

/** The files at `path`: itself when a file (a symlink there followed), every regular file below it when a directory. */
async function listedFiles(path: string): Promise<string[]> {
  const status = await stat(path).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return undefined;
    throw error;
  });
  if (status === undefined) return [];
  if (status.isFile()) return [path];
  if (status.isDirectory()) return regularFilesBelow(path);
  throw new Error(`${path} is neither a file nor a directory`);
}

/** Every regular file below `directory`, recursively; symlinks inside it are not followed. */
async function regularFilesBelow(directory: string): Promise<string[]> {
  const entries = await readdir(directory, { withFileTypes: true });
  const nested = await Promise.all(
    entries.map(async (entry) => {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) return regularFilesBelow(path);
      return entry.isFile() ? [path] : [];
    }),
  );
  return nested.flat();
}

/** `~` and `~/…` against the home directory, as harness-bridge's merge names extension items in provenance. */
function expandHome(path: string): string {
  if (path === "~") return homedir();
  if (path.startsWith("~/")) return join(homedir(), path.slice(2));
  return path;
}

async function exists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}
