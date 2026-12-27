// Builds the private Pi agent dir of a session with an agent definition: its MCP servers, selected settings and
// links to the user's login, models and listed entries.
import { existsSync } from "node:fs";
import { mkdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

import type { McpServer } from "harness-bridge";

import type { ResolvedPiDefinition } from "./definition";
import { isPlainObject } from "../values";

// Linked, not copied, so that a login Pi refreshes stays the user's.
const LINKED_USER_AGENT_FILES = ["auth.json", "models.json", "models-store.json"];

// Pi downloads `fd` and `rg` there.
const USER_BIN_DIR = "bin";

const PRIVATE_FILE_MODE = 0o600;

/** No `agentDirEntries` entry or `agentDirFiles` path may lie at or under one of these. */
export const BUILT_AGENT_DIR_NAMES: ReadonlySet<string> = new Set([
  ...LINKED_USER_AGENT_FILES,
  USER_BIN_DIR,
  "mcp.json",
  "settings.json",
]);

/** Removes `directory` and builds it anew, so no Pi process of the session may be running. */
export async function buildSessionAgentDir(
  directory: string,
  userAgentDir: string,
  definition: ResolvedPiDefinition,
): Promise<void> {
  await rm(directory, { recursive: true, force: true });
  await mkdir(directory, { recursive: true });
  // Pi creates a missing linked file through its link, but not a missing directory
  await mkdir(userAgentDir, { recursive: true });
  for (const file of LINKED_USER_AGENT_FILES) await symlink(join(userAgentDir, file), join(directory, file));
  // Owner-only: it can hold a server's key or token.
  await writeFile(join(directory, "mcp.json"), piMcpConfig(definition.mcpServers), { mode: PRIVATE_FILE_MODE });
  await linkAgentDirEntries(directory, userAgentDir, [USER_BIN_DIR, ...definition.agentDirEntries]);
  await writeAgentDirFiles(directory, definition.agentDirFiles);
  if (definition.settingsKeys !== undefined) {
    await writeFile(join(directory, "settings.json"), await selectedUserSettings(userAgentDir, definition.settingsKeys));
  }
}

function piMcpConfig(servers: McpServer[]): string {
  const entries = servers.map((server) => {
    const connection =
      "command" in server
        ? { command: server.command, args: server.args, env: piLiteralValues(server.env) }
        : { url: server.url, headers: piLiteralValues(server.headers) };
    return [server.name, { ...connection, description: server.description, ...piToolExposure(server) }] as const;
  });
  return JSON.stringify({ mcpServers: Object.fromEntries(entries) }, null, 2);
}

// `hidden` tools are unreachable for the model and for codemode scripts alike.
function piToolExposure({ tools, isOnDemand }: McpServer) {
  const exposure = isOnDemand === true ? "deferred" : "direct";
  if (tools === undefined) return { exposure };
  // Pi reads `*` in a key as a pattern, which would expose more than the one name listed
  const exactNames = tools.filter((tool) => !tool.includes("*"));
  return { exposure: "hidden", toolExposure: Object.fromEntries(exactNames.map((tool) => [tool, exposure])) };
}

function piLiteralValues(values: Record<string, string> | undefined): Record<string, string> | undefined {
  if (values === undefined) return undefined;
  // Pi expands `${VAR}` and runs `!command`; a `$` before each `$` or `!` keeps them literal.
  const escape = (value: string) => value.replace(/[$!]/g, "$$$&");
  return Object.fromEntries(Object.entries(values).map(([key, value]) => [key, escape(value)]));
}

async function linkAgentDirEntries(directory: string, userAgentDir: string, entries: string[]): Promise<void> {
  for (const entry of entriesToLink(entries)) {
    const target = join(userAgentDir, entry);
    if (!existsSync(target)) continue;
    const link = join(directory, entry);
    await mkdir(dirname(link), { recursive: true });
    await symlink(target, link);
  }
}

/** Normalized and without duplicates; an entry under another listed one is reached through that one's link. */
function entriesToLink(entries: string[]): string[] {
  const normalized = [...new Set(entries.map(normalizedAgentDirPath))];
  const isUnderOtherEntry = (entry: string) => normalized.some((other) => entry.startsWith(`${other}/`));
  return normalized.filter((entry) => !isUnderOtherEntry(entry));
}

function normalizedAgentDirPath(path: string): string {
  return path
    .split("/")
    .filter((segment) => segment !== "" && segment !== ".")
    .join("/");
}

async function writeAgentDirFiles(directory: string, files: { [relativePath: string]: string }): Promise<void> {
  for (const [relativePath, content] of Object.entries(files)) {
    const filePath = join(directory, normalizedAgentDirPath(relativePath));
    await mkdir(dirname(filePath), { recursive: true });
    await writeFile(filePath, content);
  }
}

async function selectedUserSettings(userAgentDir: string, settingsKeys: string[]): Promise<string> {
  const userSettings = await readUserSettings(join(userAgentDir, "settings.json"));
  const presentKeys = settingsKeys.filter((key) => Object.hasOwn(userSettings, key));
  const selected = Object.fromEntries(presentKeys.map((key) => [key, userSettings[key]]));
  return JSON.stringify(selected, null, 2);
}

async function readUserSettings(settingsPath: string): Promise<Record<string, unknown>> {
  if (!existsSync(settingsPath)) return {};
  const parsed: unknown = JSON.parse(await readFile(settingsPath, "utf8"));
  if (!isPlainObject(parsed)) throw new Error(`The user's Pi settings ${settingsPath} hold no JSON object`);
  return parsed;
}
