// Builds the Pi agent dir of one session with a setup, from scratch at every start of its Pi process.
// - Pi reads MCP servers only from `<agent dir>/mcp.json`, so a session that loads exactly its definition needs an
//   agent dir of its own; it lies in the engine's `stateDir` (`launch.ts` chooses where), never in the user's
// - Contents: links to the user's `auth.json`, `models.json`, `models-store.json` (links, so a login Pi refreshes
//   stays the user's); a link to the user's `bin` when it exists (Pi downloads `fd` and `rg` there, so they are not
//   fetched again at every start); `mcp.json` with exactly the definition's servers, readable by its owner only (it can
//   hold a server's key or token); a link per `agentDirEntries` entry that
//   exists in the user's agent dir (an entry under another listed one is reached through that link); each
//   `agentDirFiles` file as a regular file; `settings.json` holding the listed `settingsKeys` the user's settings have,
//   absent without `settingsKeys`; a user `settings.json` that is no JSON object fails the build
// - A server's tools are declared to the model from the start, those of an `isOnDemand` one only once Pi's tool search
//   (`launch.ts` loads it) found them; a server with `tools` hides all its others in both cases
// - The directory is removed first, so nothing of an earlier build survives. Removing deletes links, never their
//   targets; a session's own writes into its agent dir (outside linked entries) are lost at the next start
// - Pi expands `${VAR}` and runs `!command` in MCP env and header values; a `$` before each `$` or `!` keeps them literal
// - Build only while no Pi process of the session runs: it would lose its agent dir mid-run
// Takes the definition as `definition.ts` resolved it (which refuses entries and files at the names built here);
// called by `launch.ts`.
import { existsSync } from "node:fs";
import { mkdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

import type { McpServer } from "harness-bridge";

import type { ResolvedPiDefinition } from "./definition";
import { isPlainObject } from "../values";

/** What a session's agent dir takes from the user's: the login and the model catalogue. */
const LINKED_USER_AGENT_FILES = ["auth.json", "models.json", "models-store.json"];

/** Pi's managed binaries (`fd`, `rg`), shared with the user's agent dir when it has them. */
const USER_BIN_DIR = "bin";

const PRIVATE_FILE_MODE = 0o600;

/** Top-level names this build places itself: no `agentDirEntries` entry or `agentDirFiles` path may lie at or under one. */
export const BUILT_AGENT_DIR_NAMES: ReadonlySet<string> = new Set([
  ...LINKED_USER_AGENT_FILES,
  USER_BIN_DIR,
  "mcp.json",
  "settings.json",
]);

/** Rebuilds `directory` as the Pi agent dir of a session started with `definition`. */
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
  await writeFile(join(directory, "mcp.json"), piMcpConfig(definition.mcpServers), { mode: PRIVATE_FILE_MODE });
  await linkAgentDirEntries(directory, userAgentDir, [USER_BIN_DIR, ...definition.agentDirEntries]);
  await writeAgentDirFiles(directory, definition.agentDirFiles);
  if (definition.settingsKeys !== undefined) {
    await writeFile(join(directory, "settings.json"), await selectedUserSettings(userAgentDir, definition.settingsKeys));
  }
}

/** The session's `mcp.json`: exactly `servers`, each exposing all its tools or those it lists. */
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

/** How Pi exposes a server's tools: `hidden` ones are unreachable for the model and for codemode scripts alike. */
function piToolExposure({ tools, isOnDemand }: McpServer) {
  const exposure = isOnDemand === true ? "deferred" : "direct";
  if (tools === undefined) return { exposure };
  // Pi reads `*` in a key as a pattern, which would expose more than the one name listed
  const exactNames = tools.filter((tool) => !tool.includes("*"));
  return { exposure: "hidden", toolExposure: Object.fromEntries(exactNames.map((tool) => [tool, exposure])) };
}

function piLiteralValues(values: Record<string, string> | undefined): Record<string, string> | undefined {
  if (values === undefined) return undefined;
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

/** `entries` normalized to `/`-joined segments, without duplicates and without entries under another listed one. */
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

/** The listed keys the user's `settings.json` has, with their values; none when it is missing, a throw when it is no JSON object. */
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
