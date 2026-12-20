/**
 * Builds `createSession`'s agent definition from a named role file (contract role-files), the way harness-bridge's
 * `runRole` builds it: harness-bridge does not export that builder.
 *
 * - Consumes: harness-bridge's `loadRole` (role-file format) and `roles/<name>.role.md` under the roles folder;
 *   pi-host's tool server (`../tools/host.ts`, contract gigachad-tool-server) for a role's `serverTools`
 * - Provides: `roleDefinition`, used by the engine bridge (`index.ts`) for `createSession` with `role: <name>`
 *
 * Invariants:
 * - The role file is re-read on every call: a role edit applies to the next thread without restart
 * - `extras` only from the role's `harness.<id>` entry of the session's harness; its `extensions` paths are made
 *   absolute (`~` to home, relative to the role file's folder), since the fork accepts only absolute paths
 * - The workspace's `AGENTS.md`, when present, is appended to the context files once
 * - Every role problem fails `invalid_input`; so does a role naming a tool server other than the running one
 * - A role with `serverTools` gets a grant of the tool server, issued last so no earlier failure leaks it; its MCP
 *   entry follows the role's own `mcpServers`. The caller binds it to the new session or revokes it
 */
import { access } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { EngineError, loadRole, RoleError, type AgentDefinition, type HarnessId, type Json, type Role } from "harness-bridge";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
import { isRecord } from "../json.ts";

/** The repository's `roles/` folder. */
export const ROLES_DIRECTORY = resolve(import.meta.dir, "../../../roles");

const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_FILE_SUFFIX = ".role.md";
const WORKSPACE_GUIDE = "AGENTS.md";

/** An agent definition and the tool grant in it, undefined for a role without `serverTools`. */
export type RoleDefinition = { agent: AgentDefinition; grant?: ToolGrant };

/** The definition of role `roleName` for a session on `harness` in `workspace`, its server tools from `toolServer`. */
export async function roleDefinition(
  roleName: unknown,
  session: { harness: HarnessId; workspace: string },
  rolesDirectory: string,
  toolServer?: ToolServer,
): Promise<RoleDefinition> {
  const role = await loadNamedRole(roleName, rolesDirectory);
  const serverTools = servedTools(role, toolServer);
  const hasExtras = Object.hasOwn(role.harnessExtras, session.harness);
  const agent: AgentDefinition = {
    systemPrompt: role.systemPrompt,
    tools: [...role.tools],
    mcpServers: [...role.mcpServers],
    skills: role.skills.map((skill) => ({ ...skill })),
    contextFiles: await contextFiles(role, session.workspace),
    ...(hasExtras ? { extras: withAbsoluteExtensions(role.harnessExtras[session.harness]!, dirname(role.path)) } : {}),
  };
  if (!serverTools) return { agent };
  const grant = serverTools.server.issue({ role: role.name, tools: serverTools.tools });
  agent.mcpServers.push(grant.mcpServer);
  return { agent, grant };
}

/** The tools the role lists of `toolServer`, undefined when it lists none; a role naming another server fails. */
function servedTools(role: Role, toolServer: ToolServer | undefined): { server: ToolServer; tools: readonly string[] } | undefined {
  const serverNames = Object.keys(role.serverTools);
  if (serverNames.length === 0) return undefined;
  const unknownServer = serverNames.find((name) => name !== toolServer?.name);
  if (unknownServer !== undefined || !toolServer) {
    const running = toolServer ? `only ${toolServer.name}` : "none";
    throw new EngineError("invalid_input", `role ${role.name} names tool server ${unknownServer}; pi-host runs ${running}`);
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

/** The role's context files in order (a `workspace:` one only when present), then the workspace's AGENTS.md. */
async function contextFiles(role: Role, workspace: string): Promise<{ path: string }[]> {
  const paths: string[] = [];
  for (const contextFile of role.contextFiles) {
    if (contextFile.root === "role") paths.push(contextFile.path);
    else if (await exists(resolve(workspace, contextFile.path))) paths.push(resolve(workspace, contextFile.path));
  }
  const workspaceGuide = resolve(workspace, WORKSPACE_GUIDE);
  if (!paths.includes(workspaceGuide) && (await exists(workspaceGuide))) paths.push(workspaceGuide);
  return paths.map((path) => ({ path }));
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
