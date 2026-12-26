// The MCP servers of a Claude bundle (`.mcp.json`, `mcpServers` of plugin.json) as connectors (contract `connectors`).
// - A placeholder `${VAR}` stands for a secret the owner has: one alone in a header or environment entry becomes the
//   connector's sign-in, any other keeps the server from becoming a connector, since a definition holds no secret
// - Claude's own variables (`${CLAUDE_...}`) are no secrets and have no value here; the bundle's folder is filled in before
// - A server without a connector and every setting without effect is an `unapplied` entry
// Works with `../connectors/connector.ts` (`parseConnector` has the last word) and `claudeBundle.ts`, its caller.
import { parseConnector, type Connector, type ConnectorSignIn } from "../connectors/connector";
import { EngineError } from "../contract";
import { isPlainObject } from "../values";
import type { UnappliedField } from "./claudeAgentFile";

/** How texts of a bundle name the folder it lies in. */
export const BUNDLE_FOLDER_VARIABLE = "${CLAUDE_PLUGIN_ROOT}";
const BUNDLE_FOLDER = /\$(?:\{CLAUDE_PLUGIN_ROOT\}|CLAUDE_PLUGIN_ROOT\b)/g;
const PLACEHOLDER_WITH_DEFAULT = /\$\{[^}:]+:-([^}]*)\}/g;
const PLACEHOLDER = /\$\{[^}]*\}/;
/** `<prefix>${VAR}` with nothing behind it and no variable of Claude's own. */
const KEY_PLACEHOLDER = /^([^$]*)\$\{(?!CLAUDE_)[^}]+\}$/;
const HTTP_TYPES: unknown[] = ["http", "streamable-http"];
const LOOPBACK_HOST = /^(localhost|127(\.\d+){3}|\[::1\])$/;

type ServerFields = Record<string, unknown>;
/** `settings`: those without effect here, by their path in the server. */
type ReadServer = Pick<Connector, "connection" | "signIn"> & { settings: string[] };
type Key = { name: string; prefix: string };

/** `folder`: absolute. `description`: may be empty. */
type Bundle = { folder: string; description: string };

/** Why a server becomes no connector; `message` is fit to show. */
class RefusedServer extends Error {}

export function withBundleFolder(text: string, folder: string): string {
  return text.replace(BUNDLE_FOLDER, () => folder);
}

/** `value`: the servers by name, with or without the wrapper `mcpServers`. */
export function claudeConnectors(value: unknown, bundle: Bundle, unapplied: UnappliedField[]): Connector[] {
  const servers = isPlainObject(value) && isPlainObject(value.mcpServers) ? value.mcpServers : value;
  if (!isPlainObject(servers)) {
    unapplied.push({ field: "mcpServers", text: "The bundle's MCP servers are not written as an object and are left out." });
    return [];
  }
  return Object.entries(servers).flatMap(([name, server]) => {
    const field = `mcpServers.${name}`;
    try {
      const { settings, ...read } = readServer(filledIn(server, bundle.folder));
      const connector = parseConnector({ name, label: name, description: bundle.description, ...read });
      const ignoredSettings = settings.map((setting) => ({
        field: `${field}.${setting}`,
        text: `The setting "${setting}" of the MCP server "${name}" has no effect here.`,
      }));
      unapplied.push(...ignoredSettings);
      return [connector];
    } catch (error) {
      const isRefusal = error instanceof RefusedServer || (error instanceof EngineError && error.code === "invalid_input");
      if (!isRefusal) throw error;
      unapplied.push({ field, text: `The MCP server "${name}" is left out: ${error.message}.` });
      return [];
    }
  });
}

function readServer(server: unknown): ReadServer {
  if (!isPlainObject(server)) throw new RefusedServer("it is not written as an object");
  const { type } = server;
  const isHttp = HTTP_TYPES.includes(type) || (type === undefined && server.url !== undefined);
  const isStdio = type === "stdio" || (type === undefined && server.command !== undefined);
  if (isHttp) return readHttpServer(server);
  if (isStdio) return readStdioServer(server);
  throw new RefusedServer(type === undefined ? "it has neither url nor command" : `its type "${type}" is not supported`);
}

function readHttpServer({ type: _type, url, headers, oauth, ...others }: ServerFields): ReadServer {
  refusePlaceholder(url, "its address");
  const { rest, key } = takeKey(headers, "header");
  const hasFixedLogin = Object.keys(rest ?? {}).some((header) => header.toLowerCase() === "authorization");
  if (hasFixedLogin) throw new RefusedServer("its Authorization header holds a login that is written out");

  const connection = { type: "http", url, ...(rest !== undefined && { headers: rest }) } as Connector["connection"];
  const settings = Object.keys(others);
  if (key !== null) {
    const signIn: ConnectorSignIn = { type: "key", header: key.name, prefix: key.prefix };
    return { connection, signIn, settings: withOauth(settings, oauth) };
  }
  if (isLoopback(url)) return { connection, signIn: { type: "none" }, settings: withOauth(settings, oauth) };

  const { signIn, ignored } = browserSignIn(oauth);
  return { connection, signIn, settings: [...settings, ...ignored.map((name) => `oauth.${name}`)] };
}

function readStdioServer({ type: _type, command, args = [], env, ...others }: ServerFields): ReadServer {
  refusePlaceholder(command, "its command");
  refusePlaceholder(args, "its arguments");
  const { rest, key } = takeKey(env, "environment variable");
  if (key !== null && key.prefix !== "") {
    throw new RefusedServer(`its environment variable ${key.name} mixes a secret with other text`);
  }
  const connection = { type: "stdio", command, args, ...(rest !== undefined && { env: rest }) } as Connector["connection"];
  const signIn: ConnectorSignIn = key === null ? { type: "none" } : { type: "key", environmentVariable: key.name };
  return { connection, signIn, settings: Object.keys(others) };
}

function browserSignIn(oauth: unknown): { signIn: ConnectorSignIn; ignored: string[] } {
  if (!isPlainObject(oauth)) return { signIn: { type: "browser" }, ignored: [] };
  const { clientId, callbackPort, scopes, ...others } = oauth;
  const needsOwnClient = clientId !== undefined || callbackPort !== undefined;
  const scopeList = typeof scopes === "string" ? scopes.split(/\s+/).filter((scope) => scope !== "") : scopes;
  const signIn = {
    type: "browser",
    ...(scopeList !== undefined && { scopes: scopeList }),
    ...(needsOwnClient && { ownClient: callbackPort === undefined ? {} : { callbackPort } }),
  } as ConnectorSignIn;
  return { signIn, ignored: Object.keys(others) };
}

/** The one entry whose value is a secret, taken out of the others. `rest`: undefined when nothing is left. */
function takeKey(entries: unknown, entryKind: string): { rest: unknown; key: Key | null } {
  if (!isPlainObject(entries)) return { rest: entries, key: null };
  const rest: Record<string, unknown> = {};
  const keys: Key[] = [];
  for (const [name, value] of Object.entries(entries)) {
    if (typeof value !== "string" || !PLACEHOLDER.test(value)) {
      rest[name] = value;
      continue;
    }
    const prefix = KEY_PLACEHOLDER.exec(value)?.[1];
    if (prefix === undefined) throw new RefusedServer(`its ${entryKind} ${name} holds a value that cannot be filled in here`);
    keys.push({ name, prefix });
  }
  if (keys.length > 1) throw new RefusedServer("it needs more than one secret");
  return { rest: Object.keys(rest).length === 0 ? undefined : rest, key: keys[0] ?? null };
}

function withOauth(settings: string[], oauth: unknown): string[] {
  return oauth === undefined ? settings : [...settings, "oauth"];
}

function refusePlaceholder(value: unknown, place: string): void {
  const texts = Array.isArray(value) ? value : [value];
  const hasPlaceholder = texts.some((text) => typeof text === "string" && PLACEHOLDER.test(text));
  if (hasPlaceholder) throw new RefusedServer(`a secret or a value that cannot be filled in here stands in ${place}`);
}

/** `value` with the bundle's folder and the default of `${VAR:-default}` filled in, in every string. */
function filledIn(value: unknown, folder: string): unknown {
  if (typeof value === "string") {
    const withDefaults = value.replace(PLACEHOLDER_WITH_DEFAULT, (_match, fallback: string) => fallback);
    return withBundleFolder(withDefaults, folder);
  }
  if (Array.isArray(value)) return value.map((item) => filledIn(item, folder));
  if (!isPlainObject(value)) return value;
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, filledIn(item, folder)]));
}

function isLoopback(url: unknown): boolean {
  return typeof url === "string" && LOOPBACK_HOST.test(URL.parse(url)?.hostname ?? "");
}
