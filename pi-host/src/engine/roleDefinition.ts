/**
 * Builds `createSession`'s input from a named role file (contract role-files): its agent definition and, without a
 * requested harness, the role's default harness, model and thinking, the way harness-bridge's `runRole` builds them:
 * harness-bridge does not export that builder.
 *
 * - Consumes: harness-bridge's `loadRole` (role-file format) and `roles/<name>.role.md` under the roles folder;
 *   pi-host's tool server (`../tools/host.ts`, contract gigachad-tool-server) for a role's `serverTools.gigachad`;
 *   agent-factory's grants (`factoryGrants.ts`, contract thread-supervisor) for its `serverTools.factory`
 * - Provides: `roleSession`, used by the engine bridge (`index.ts`) for `createSession` with `role: <name>`;
 *   `roleSetup`, the same definition without grants for an existing thread (`threadSetup.ts`)
 *
 * Invariants:
 * - The role file is re-read on every call: a role edit applies to the next thread without restart
 * - A requested harness (not absent or null) keeps the caller's harness, model and thinking as they are; without one
 *   all three come from the role's `defaults` (`loadRole` refuses a role without `defaults.harness` and `.model`)
 * - `extras` only from the role's `harness.<id>` entry of the session's harness; its `extensions` paths are made
 *   absolute (`~` to home, relative to the role file's folder), since the fork accepts only absolute paths; every
 *   other key (Pi's `agentDirEntries`, `settingsKeys`) passes unchanged, except `agentDirCopies` (contract
 *   pi-agent-dir-copies): replaced by `agentDirFiles`, the listed files of the user's Pi agent dir (`PI_CODING_AGENT_DIR`,
 *   else `~/.pi/agent`) read anew at every call; a missing path is skipped, any other read failure fails `invalid_input`
 * - Context files in harness-bridge's `runRole` order: the role's global list, then the session harness's own
 *   (`harness.<id>.contextFiles`, never another harness's); the workspace's `AGENTS.md`, when present, follows once
 * - Every role problem fails `invalid_input`; so does a role naming a tool server other than the running one or `factory`
 * - A role gets one grant per server its `serverTools` lists, issued last so no earlier failure leaks one: the factory
 *   grant first (the CLI call may fail), then the gigachad one; their MCP entries follow the role's own `mcpServers`,
 *   gigachad's first. The caller binds them to the new session or revokes them. No `serverTools.factory`, no CLI call
 */
import { access, readdir, readFile, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join, relative, resolve, sep } from "node:path";
import { EngineError, loadRole, RoleError, type AgentDefinition, type HarnessId, type Json, type Role } from "harness-bridge";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
import { isRecord } from "../json.ts";
import { createFactoryGrants, FACTORY_SERVER, type FactoryGrants } from "./factoryGrants.ts";

/** The repository's `roles/` folder. */
export const ROLES_DIRECTORY = resolve(import.meta.dir, "../../../roles");

const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_FILE_SUFFIX = ".role.md";
const WORKSPACE_GUIDE = "AGENTS.md";

/** The fields a role's `defaults` replace when the caller names no harness. */
const MODEL_FIELDS = new Set(["harness", "model", "thinking"]);

/** An agent definition and the tool grants in it, one per server the role's `serverTools` lists. */
type RoleDefinition = { agent: AgentDefinition; grants: ToolGrant[] };

/**
 * A role's agent definition without its server grants (`mcpServers` holds the role's own only), and the tools the role
 * lists on pi-host's tool server and on agent-factory's, undefined where it lists none.
 */
export type RoleSetup = { agent: AgentDefinition; gigachadTools?: readonly string[]; factoryTools?: readonly string[] };

/** `createSession`'s input and the tool grants its agent definition holds. */
export type RoleSession = { input: Record<string, unknown>; grants: ToolGrant[] };

/**
 * `createSession`'s input (without `role`) for role `roleName`: `agent` added, the role's defaults without a harness,
 * its server tools from `toolServer` and `factoryGrants`.
 */
export async function roleSession(
  roleName: unknown,
  request: Record<string, unknown>,
  rolesDirectory: string,
  toolServer?: ToolServer,
  factoryGrants: FactoryGrants = createFactoryGrants(),
): Promise<RoleSession> {
  if (typeof request.workspace !== "string") throw new EngineError("invalid_input", "createSession expects a workspace string");
  const isHarnessRequested = request.harness !== undefined && request.harness !== null;
  if (isHarnessRequested && typeof request.harness !== "string") {
    throw new EngineError("invalid_input", "createSession expects harness to be a string or absent");
  }
  const role = await loadNamedRole(roleName, rolesDirectory);
  const session = isHarnessRequested ? request : withDefaults(request, role.defaults);
  const definitionTarget = { harness: session.harness as HarnessId, workspace: request.workspace };
  const { agent, grants } = await roleDefinition(role, definitionTarget, toolServer, factoryGrants);
  return { input: { ...session, agent }, grants };
}

/** The setup of role `roleName` for an existing thread on `harness` in `workspace`, its server names checked against `toolServer`. */
export async function roleSetup(
  roleName: unknown,
  thread: { harness: HarnessId; workspace: string },
  rolesDirectory: string,
  toolServer?: ToolServer,
): Promise<RoleSetup> {
  return roleAgent(await loadNamedRole(roleName, rolesDirectory), thread, toolServer);
}

/** `request` with its harness, model and thinking replaced by the role's `defaults`. */
function withDefaults(request: Record<string, unknown>, defaults: Role["defaults"]): Record<string, unknown> {
  const otherFields = Object.entries(request).filter(([field]) => !MODEL_FIELDS.has(field));
  return { ...Object.fromEntries(otherFields), ...defaults };
}

/** The definition of `role` for a session on `harness` in `workspace`, its server tools from `toolServer` and `factoryGrants`. */
async function roleDefinition(
  role: Role,
  session: { harness: HarnessId; workspace: string },
  toolServer: ToolServer | undefined,
  factoryGrants: FactoryGrants,
): Promise<RoleDefinition> {
  const { agent, gigachadTools, factoryTools } = await roleAgent(role, session, toolServer);
  const factoryGrant = factoryTools ? await factoryGrants.issue({ role: role.name, tools: factoryTools }) : undefined;
  const gigachadGrant = gigachadTools ? toolServer?.issue({ role: role.name, tools: gigachadTools }) : undefined;
  const grants = [gigachadGrant, factoryGrant].filter((grant) => grant !== undefined);
  agent.mcpServers.push(...grants.map((grant) => grant.mcpServer));
  return { agent, grants };
}

/** The definition of `role` for a session on `harness` in `workspace` without grants, and its server tools. */
async function roleAgent(
  role: Role,
  session: { harness: HarnessId; workspace: string },
  toolServer: ToolServer | undefined,
): Promise<RoleSetup> {
  const gigachadTools = servedTools(role, toolServer)?.tools;
  const hasExtras = Object.hasOwn(role.harnessExtras, session.harness);
  const extras = hasExtras ? await resolvedExtras(role.harnessExtras[session.harness]!, dirname(role.path)) : undefined;
  const agent: AgentDefinition = {
    systemPrompt: role.systemPrompt,
    tools: [...role.tools],
    mcpServers: [...role.mcpServers],
    skills: await expandedSkills(role.skills),
    contextFiles: await contextFiles(role, session.harness, session.workspace),
    ...(extras !== undefined ? { extras } : {}),
  };
  return { agent, gigachadTools, factoryTools: role.serverTools[FACTORY_SERVER] };
}

const SKILL_FILE = "SKILL.md";

/**
 * The role's skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)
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
 * The tools the role lists of `toolServer`, undefined when it lists none; a role naming a server that is neither
 * `toolServer` nor `factory` fails.
 */
function servedTools(role: Role, toolServer: ToolServer | undefined): { server: ToolServer; tools: readonly string[] } | undefined {
  const serverNames = Object.keys(role.serverTools).filter((name) => name !== FACTORY_SERVER);
  if (serverNames.length === 0) return undefined;
  const unknownServer = serverNames.find((name) => name !== toolServer?.name);
  if (unknownServer !== undefined || !toolServer) {
    const running = toolServer ? `${toolServer.name} and ${FACTORY_SERVER}` : `only ${FACTORY_SERVER}`;
    throw new EngineError("invalid_input", `role ${role.name} names tool server ${unknownServer}; pi-host serves ${running}`);
  }
  return { server: toolServer, tools: role.serverTools[toolServer.name]! };
}

async function loadNamedRole(roleName: unknown, rolesDirectory: string): Promise<Role> {
  const isRoleName = typeof roleName === "string" && ROLE_NAME.test(roleName);
  if (!isRoleName) {
    throw new EngineError("invalid_input", `role must be null or a name matching ${ROLE_NAME}, got ${JSON.stringify(roleName)}`);
  }
  try {
    return await loadRole(join(rolesDirectory, `${roleName}${ROLE_FILE_SUFFIX}`));
  } catch (error) {
    if (!(error instanceof RoleError)) throw error;
    throw new EngineError("invalid_input", `role ${roleName} ${error.code}: ${error.issues.join("; ")}`);
  }
}

/**
 * The role's global context files, then `harness`'s own (a `workspace:` one only when present), then the workspace's
 * AGENTS.md.
 */
async function contextFiles(role: Role, harness: HarnessId, workspace: string): Promise<{ path: string }[]> {
  const harnessContextFiles = role.harnessContextFiles?.[harness] ?? [];
  const paths: string[] = [];
  for (const contextFile of [...role.contextFiles, ...harnessContextFiles]) {
    if (contextFile.root === "role") paths.push(contextFile.path);
    else if (await exists(resolve(workspace, contextFile.path))) paths.push(resolve(workspace, contextFile.path));
  }
  const workspaceGuide = resolve(workspace, WORKSPACE_GUIDE);
  if (!paths.includes(workspaceGuide) && (await exists(workspaceGuide))) paths.push(workspaceGuide);
  return paths.map((path) => ({ path }));
}

/** `extras` as the harness receives them: `extensions` absolute, `agentDirCopies` replaced by `agentDirFiles`. */
async function resolvedExtras(extras: Json, roleDirectory: string): Promise<Json> {
  const absoluteExtras = withAbsoluteExtensions(extras, roleDirectory);
  if (!isRecord(absoluteExtras) || !Array.isArray(absoluteExtras.agentDirCopies)) return absoluteExtras;
  const { agentDirCopies, ...otherExtras } = absoluteExtras;
  // loadRole has checked that every entry is a relative path inside the agent dir
  return { ...otherExtras, agentDirFiles: await agentDirFiles(agentDirCopies as string[]) };
}

/** The user's Pi agent dir: `PI_CODING_AGENT_DIR`, else `~/.pi/agent`. */
function userAgentDirectory(): string {
  const configured = process.env.PI_CODING_AGENT_DIR;
  return configured ? resolve(expandHome(configured)) : join(homedir(), ".pi", "agent");
}

/** The content of every file `copies` lists in the user's agent dir, keyed by its path relative to it. */
async function agentDirFiles(copies: readonly string[]): Promise<Record<string, string>> {
  const agentDirectory = userAgentDirectory();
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

/** `extras` with each path of its `extensions` list absolute. */
function withAbsoluteExtensions(extras: Json, roleDirectory: string): Json {
  if (!isRecord(extras) || !Array.isArray(extras.extensions)) return extras;
  const extensions = extras.extensions.map((path) => (typeof path === "string" ? resolve(roleDirectory, expandHome(path)) : path));
  return { ...extras, extensions };
}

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
