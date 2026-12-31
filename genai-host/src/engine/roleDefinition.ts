/**
 * Resolves a role thread's setup for a workspace (its role, place files, agent and deviations) and checks deviations.
 * Files are read anew on every call; an unusable role, place file, agent or deviation rejects with an `EngineError`.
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
import { SPAWN_SUBAGENT_TOOL_NAME } from "../tools/subagents.ts";
import type { ThreadAgent } from "./agents.ts";
import { FACTORY_SERVER, type FactoryGrants, type ThreadGrant } from "./factoryGrants.ts";

export const ROLES_DIRECTORY = resolve(import.meta.dir, "../../../roles");

const PI_HARNESS = "pi-bare";
const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_FILE_SUFFIX = ".role.md";
const SKILL_FILE = "SKILL.md";
const DEVIATION_FIELDS: ReadonlySet<string> = new Set(["harness", "model", "thinking", "hide", "contextFiles"]);
const DEVIATION_TEXT_FIELDS = ["harness", "model", "thinking"] as const;

/** What one thread changes about its role and places. */
export type Deviations = {
  harness?: string;
  model?: string;
  thinking?: string;
  hide?: { tools?: string[] };
  /** Absolute paths, added to the place's context files. */
  contextFiles?: string[];
};

export type ThreadConfig = { role: string; deviations: Deviations; agent?: ThreadAgent | null };

/**
 * `globalPlaceFile`: undefined reads `~/.config/agents/place.md`, null no global file.
 * `hasPlugins`: whether the workspace's project has a gigachad plugin; left out, none has.
 */
export type PlaceOptions = {
  rolesDirectory: string;
  globalPlaceFile?: string | null;
  hasPlugins?: (workspace: string) => Promise<boolean>;
};

/** An agent definition still without tool server grants, and the tools each server is to be granted. */
export type PlaceSetup = { agent: AgentDefinition; gigachadTools?: readonly string[]; factoryTools?: readonly string[] };

/** Rejects also when `options.hasPlugins` does. */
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

async function withFilesInVersion(place: ResolvedPlace): Promise<ResolvedPlace> {
  const { extras, skills } = place.definition;
  const copiedFiles = Object.entries(await copiedAgentDirFiles(extras));
  const sortedFiles = copiedFiles.toSorted(([first], [second]) => (first < second ? -1 : 1));
  const sortedSkillPaths = (await expandedSkills(skills)).map((skill) => skill.path).toSorted();
  const filesHash = new Bun.CryptoHasher("sha256").update(JSON.stringify([sortedFiles, sortedSkillPaths])).digest("hex");
  return { ...place, version: `${place.version}+files:${filesHash}` as ResolvedPlace["version"] };
}

async function withPluginTools(place: ResolvedPlace, workspace: string, options: PlaceOptions): Promise<ResolvedPlace> {
  const listsPluginTools = Object.values(place.serverTools).some((tools) => tools.some((tool) => PLUGIN_TOOLS.includes(tool)));
  if (!listsPluginTools) return place;
  const hasPlugins = await options.hasPlugins?.(workspace);
  // The version names the plugins, so a project's first one reaches a running thread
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

/** Rejects when `place` names a tool server other than `toolServer` or agent-factory's. */
export async function placeSetup(place: ResolvedPlace, toolServer?: ToolServer): Promise<PlaceSetup> {
  const definition = await completedDefinition(place);
  const gigachadTools = gigachadServerTools(place, toolServer);
  // agent-factory's Pi extension registers a tool of the same name, whose reports wake no session
  const hasOwnSubagents = place.harness === PI_HARNESS && gigachadTools?.includes(SPAWN_SUBAGENT_TOOL_NAME);
  const agent: AgentDefinition = {
    ...definition,
    tools: [...definition.tools],
    mcpServers: [...definition.mcpServers],
    skills: await expandedSkills(definition.skills),
    contextFiles: [...definition.contextFiles],
    ...(hasOwnSubagents ? { toolLimit: { except: [SPAWN_SUBAGENT_TOOL_NAME] } } : {}),
  };
  return { agent, gigachadTools, factoryTools: place.serverTools[FACTORY_SERVER] };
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

/** Replaces each skills folder by its skills: Claude takes only folders that hold a `SKILL.md`. */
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
