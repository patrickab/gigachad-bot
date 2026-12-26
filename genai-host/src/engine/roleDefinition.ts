/**
 * A role thread's place (contract thread-config, contract places): resolved by harness-bridge's `resolvePlace` from the
 * global place file, the role file picked by name from the roles folder, the workspace repository's project place file
 * the thread's agent (contract agent-definition) and its deviations, its Pi extras completed by harness-bridge's `completedDefinition`, the rest here.
 *
 * - Consumes: harness-bridge's `resolvePlace`, `completedDefinition` and `copiedAgentDirFiles`; `roles/<name>.role.md`
 *   under the roles folder;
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
 * - An agent nobody knows is `not_found`, unlike a missing role file; a broken or unreadable one is `invalid_input`
 * - Skills folders are expanded into their skills here; the Pi `extensions` and `agentDirCopies` are completed by
 *   harness-bridge (`places/piExtras.ts`), which reads the copied files anew at every call
 * - The plugin tools (`../tools/plugins.ts`) are left out unless the workspace's project has a plugin; with one, the
 *   version says so, so the first plugin reaches a running thread with its next turn
 * - The version covers the place and role files, the agent with the prompts it names, the deviations, that plugin suffix, and a hash of the copied agent dir
 *   files (path and content) and of the expanded skills' paths, whatever order they are listed in on disk. Not covered:
 *   the content of skills, context files and extensions
 * - One grant per server of the resolved `serverTools`, issued last so no earlier failure leaks one: the factory grant
 *   first (the CLI call may fail), then the gigachad one; their MCP entries follow the layers' own `mcpServers`,
 *   gigachad's first. The caller binds them to the new session or revokes them. No `serverTools.factory`, no CLI call
 */
import { access, readdir } from "node:fs/promises";
import { isAbsolute, join, resolve } from "node:path";
import {
  completedDefinition,
  copiedAgentDirFiles,
  EngineError,
  PlaceError,
  resolvePlace,
  RoleError,
  type AgentDefinition,
  type ResolvedPlace,
  type ResolveOptions,
  type ThreadDeviations,
} from "harness-bridge";
import type { ToolServer } from "harness-bridge/tools";
import { isRecord } from "../json.ts";
import { PLUGIN_TOOLS } from "../tools/plugins.ts";
import type { ThreadAgent } from "./agents.ts";
import { FACTORY_SERVER, type FactoryGrants, type ThreadGrant } from "./factoryGrants.ts";

/** The repository's `roles/` folder. */
export const ROLES_DIRECTORY = resolve(import.meta.dir, "../../../roles");

const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_FILE_SUFFIX = ".role.md";
const SKILL_FILE = "SKILL.md";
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

/** A thread's record in the backend: its role name, deviations and agent; an absent agent is none. */
export type ThreadConfig = { role: string; deviations: Deviations; agent?: ThreadAgent | null };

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

/** The place of a thread in `workspace` with role `roleName`, `deviations` and, when given, `agent` on top of the role. */
export async function resolveThreadPlace(
  workspace: string,
  roleName: unknown,
  deviations: Deviations,
  options: PlaceOptions,
  agent?: ResolveOptions["agent"],
): Promise<ResolvedPlace> {
  const threadDeviations = { ...deviations, role: roleFilePath(roleName, options.rolesDirectory) } as ThreadDeviations;
  try {
    const place = await resolvePlace(workspace, threadDeviations, { globalFile: options.globalPlaceFile, agent });
    return await withPluginTools(await withFilesInVersion(place), workspace, options);
  } catch (error) {
    const isUnknownAgent = error instanceof PlaceError && error.code === "not_found" && error.path === agent?.ref.id;
    if (isUnknownAgent) throw new EngineError("not_found", error.message);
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
  const copiedFiles = Object.entries(await copiedAgentDirFiles(extras));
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
  const definition = await completedDefinition(place);
  const agent: AgentDefinition = {
    ...definition,
    tools: [...definition.tools],
    mcpServers: [...definition.mcpServers],
    skills: await expandedSkills(definition.skills),
    contextFiles: [...definition.contextFiles],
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

async function exists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}
