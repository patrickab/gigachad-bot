/**
 * Builds `createSession`'s agent definition from a named role file (contract role-files), the way harness-bridge's
 * `runRole` builds it: harness-bridge does not export that builder.
 *
 * - Consumes: harness-bridge's `loadRole` (role-file format) and `roles/<name>.role.md` under the roles folder
 * - Provides: `roleDefinition`, used by the engine bridge (`index.ts`) for `createSession` with `role: <name>`
 *
 * Invariants:
 * - The role file is re-read on every call: a role edit applies to the next thread without restart
 * - `extras` only from the role's `harness.<id>` entry of the session's harness; its `extensions` paths are made
 *   absolute (`~` to home, relative to the role file's folder), since the fork accepts only absolute paths
 * - The workspace's `AGENTS.md`, when present, is appended to the context files once
 * - Every role problem fails `invalid_input`; a role naming tool servers too, as pi-host runs none
 */
import { access } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { EngineError, loadRole, RoleError, type AgentDefinition, type HarnessId, type Json, type Role } from "harness-bridge";
import { isRecord } from "../json.ts";

/** The repository's `roles/` folder. */
export const ROLES_DIRECTORY = resolve(import.meta.dir, "../../../roles");

const ROLE_NAME = /^[a-z][a-z0-9-]*$/;
const ROLE_FILE_SUFFIX = ".role.md";
const WORKSPACE_GUIDE = "AGENTS.md";

/** The definition of role `roleName` for a session on `harness` in `workspace`. */
export async function roleDefinition(
  roleName: unknown,
  session: { harness: HarnessId; workspace: string },
  rolesDirectory: string,
): Promise<AgentDefinition> {
  const role = await loadNamedRole(roleName, rolesDirectory);
  if (Object.keys(role.serverTools).length > 0) {
    throw new EngineError("invalid_input", `role ${role.name} names tool servers, which pi-host does not run`);
  }
  const hasExtras = Object.hasOwn(role.harnessExtras, session.harness);
  return {
    systemPrompt: role.systemPrompt,
    tools: [...role.tools],
    mcpServers: [...role.mcpServers],
    skills: role.skills.map((skill) => ({ ...skill })),
    contextFiles: await contextFiles(role, session.workspace),
    ...(hasExtras ? { extras: withAbsoluteExtensions(role.harnessExtras[session.harness]!, dirname(role.path)) } : {}),
  };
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
