// The searched catalogue of the connectors in the MCP registry (registry.modelcontextprotocol.io, API v0.1).
// - A server becomes a connector from its first usable way: a streamable HTTP remote, else an npm or PyPI package over
//   stdio in exactly the named version. A connector holds one key at most; anything else to configure is refused
// - Everything the registry says is untrusted: nothing of it becomes an option of npx or uvx, neither as an argument
//   nor through the environment, and nothing runs here
// - `origin.version` is a digest of the connector, so only a change of what `load` delivers is an update
// - Search lists every active server, also one that `load` then refuses
// - `find` repeats an answer, also a failed one, for a while: the store asks for each installed connector with every
//   list. A caller that leaves does not end the question; `load` always asks anew and replaces what `find` repeats
// Used by `index.ts`.
import { createHash } from "node:crypto";
import { EngineError, parseConnector, type Connector, type ConnectorSignIn } from "harness-bridge";
import { unlessAborted } from "./marketplaces";
import type { CatalogueEntry, SearchedCatalogue } from "./types";

const CATALOGUE_ID = "mcp-registry";
const LABEL = "MCP registry";
const REGISTRY_URL = "https://registry.modelcontextprotocol.io";
const ANSWER_TIMEOUT_MILLISECONDS = 15_000;
const FIND_ANSWER_KEPT_MILLISECONDS = 5 * 60 * 1000;
const PAGE_SIZE = 30;
const STATUS_KEY = "io.modelcontextprotocol.registry/official";
/** `<namespace>/<name>`; no other text may become part of a request's path. */
const SERVER_NAME = /^[A-Za-z0-9.-]+\/[\w.-]+$/;
const PLACEHOLDER = /\{[^}]*\}/;
/** `<prefix>{key}` or `<prefix>${KEY}`. */
const KEY_VALUE = /^([^${}]*)\$?\{[^{}]*\}$/;
/** Variables that steer npx, uvx or the programs they start. */
const RUNNER_VARIABLE = /^(npm_|node_|uv_|pip_|python|ld_|dyld_|xdg_|git_|ssl_|path$|home$)|_proxy$/i;
/** Parts of a server's name that say nothing about its service. */
const GENERIC_NAME_PARTS = new Set(["mcp", "server"]);

type PackageRunner = {
  command: string;
  runnerArgs: string[];
  defaultRegistry: string;
  identifier: RegExp;
  exactVersion: RegExp;
};

const PACKAGE_RUNNERS: Record<string, PackageRunner> = {
  npm: {
    command: "npx",
    runnerArgs: ["-y"],
    defaultRegistry: "https://registry.npmjs.org",
    identifier: /^(@[A-Za-z0-9~][\w.~-]*\/)?[A-Za-z0-9~][\w.~-]*$/,
    exactVersion: /^\d+\.\d+\.\d+([-+][\w.+-]+)?$/,
  },
  pypi: {
    command: "uvx",
    runnerArgs: [],
    defaultRegistry: "https://pypi.org",
    identifier: /^[A-Za-z0-9]([\w.-]*[A-Za-z0-9])?$/,
    exactVersion: /^\d+(\.\d+)*([._-]?(a|b|rc|alpha|beta|post|dev)\.?\d*)*(\+[\w.]+)?$/,
  },
};

/** A header, environment variable or argument of the registry's server format. */
type Input = {
  type?: string;
  name?: string;
  value?: string;
  default?: string;
  isRequired?: boolean;
  isSecret?: boolean;
};
type Remote = { type?: string; url?: string; headers?: Input[] };
type Package = {
  registryType?: string;
  registryBaseUrl?: string;
  identifier?: string;
  version?: string;
  transport?: { type?: string };
  runtimeArguments?: Input[];
  packageArguments?: Input[];
  environmentVariables?: Input[];
};
type Server = {
  name: string;
  version: string;
  title?: string;
  description?: string;
  websiteUrl?: string;
  repository?: { url?: string };
  remotes?: Remote[];
  packages?: Package[];
};
type ListedServer = { server: Server; _meta?: { [STATUS_KEY]?: { status?: string } } };
type ServerList = { servers: ListedServer[]; metadata?: { nextCursor?: string } };

type Way = Pick<Connector, "connection" | "signIn">;

/** Why a server cannot be used here; `message` is shown to the owner. */
class Refusal extends Error {}

export function mcpRegistry({
  registryUrl = REGISTRY_URL,
  timeoutMilliseconds = ANSWER_TIMEOUT_MILLISECONDS,
} = {}): SearchedCatalogue {
  /** null: the registry answers that there is no such thing. */
  async function ask<Answer>(path: string, signal: AbortSignal | undefined): Promise<Answer | null> {
    const timeout = AbortSignal.timeout(timeoutMilliseconds);
    try {
      const response = await fetch(`${registryUrl}/v0.1/${path}`, {
        signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      });
      if (response.status === 404) return null;
      if (!response.ok) throw new Error(`it answered with status ${response.status}`);
      return (await response.json()) as Answer;
    } catch (error) {
      signal?.throwIfAborted();
      throw unavailable(error instanceof Error ? error.message : String(error));
    }
  }

  async function findServer(entry: string, signal?: AbortSignal): Promise<Server | null> {
    if (!SERVER_NAME.test(entry)) return null;
    const path = `servers/${encodeURIComponent(entry)}/versions/latest`;
    const listed = await ask<ListedServer>(path, signal);
    return listed !== null && isActive(listed) ? listed.server : null;
  }

  const foundAnswers = new Map<string, { askedAt: number; answer: Promise<CatalogueEntry | null> }>();

  function keepAnswer(entry: string, answer: Promise<CatalogueEntry | null>): Promise<CatalogueEntry | null> {
    foundAnswers.set(entry, { askedAt: Date.now(), answer });
    return answer;
  }

  function keptAnswer(entry: string): Promise<CatalogueEntry | null> {
    const kept = foundAnswers.get(entry);
    if (kept && Date.now() - kept.askedAt < FIND_ANSWER_KEPT_MILLISECONDS) return kept.answer;

    const answer = findServer(entry).then((server) => server && catalogueEntry(server));
    // Every caller may have left before it fails.
    answer.catch(() => {});
    return keepAnswer(entry, answer);
  }

  return {
    id: CATALOGUE_ID,
    label: LABEL,
    kind: "connector",
    search: async ({ query, cursor, signal }) => {
      const parameters = new URLSearchParams({ search: query, limit: String(PAGE_SIZE), version: "latest" });
      if (cursor !== undefined) parameters.set("cursor", cursor);
      const list = await ask<ServerList>(`servers?${parameters}`, signal);
      if (!Array.isArray(list?.servers)) throw unavailable("its answer holds no list of servers");

      const entries = list.servers.filter(isActive).map(({ server }) => catalogueEntry(server));
      return { entries, nextCursor: list.metadata?.nextCursor || null };
    },
    find: (entry, signal) => unlessAborted(keptAnswer(entry), signal),
    load: async (entry, signal) => {
      const server = await findServer(entry, signal);
      keepAnswer(entry, Promise.resolve(server && catalogueEntry(server)));
      if (server === null) throw new EngineError("not_found", `No connector \`${entry}\` in the MCP registry`);
      const connector = connectorOf(server);
      const { origin } = catalogueEntry(server);
      return { content: { kind: "connector", connector }, origin, release: async () => {} };
    },
  };
}

function unavailable(reason: string): EngineError {
  return new EngineError("unavailable", `The MCP registry does not answer: ${reason}`);
}

function isActive(listed: ListedServer): boolean {
  const isReadable = typeof listed?.server?.name === "string" && typeof listed.server.version === "string";
  return isReadable && listed._meta?.[STATUS_KEY]?.status === "active";
}

function catalogueEntry(server: Server): CatalogueEntry {
  const page = [server.websiteUrl, server.repository?.url].find(isWebAddress);
  return {
    kind: "connector",
    name: server.title || server.name,
    description: server.description ?? "",
    origin: {
      catalogue: CATALOGUE_ID,
      entry: server.name,
      version: deliveredVersion(server),
      label: LABEL,
      url: page ?? null,
    },
    group: null,
    location: null,
  };
}

/** A digest of the connector; the server's own version where it cannot be used. */
function deliveredVersion(server: Server): string {
  try {
    return createHash("sha256").update(JSON.stringify(connectorOf(server))).digest("hex");
  } catch (error) {
    if (!(error instanceof EngineError)) throw error;
    return server.version;
  }
}

function isWebAddress(address: unknown): address is string {
  return typeof address === "string" && ["http:", "https:"].includes(URL.parse(address)?.protocol ?? "");
}

/** Rejects `EngineError` `invalid_input` with what the first way to run the server lacks. */
function connectorOf(server: Server): Connector {
  const remoteWays = listOf(server.remotes)
    .filter((remote) => remote.type === "streamable-http")
    .map((remote) => () => remoteWay(remote));
  const packageWays = listOf(server.packages)
    .filter(isRunnablePackage)
    .map((runnable) => () => packageWay(runnable));

  let firstRefusal: Error | undefined;
  for (const way of [...remoteWays, ...packageWays]) {
    try {
      const name = connectorName(server.name);
      const label = server.title || name;
      return parseConnector({ name, label, description: server.description ?? "", ...way() });
    } catch (error) {
      const isRefusal = error instanceof Refusal || (error instanceof EngineError && error.code === "invalid_input");
      if (!isRefusal) throw error;
      firstRefusal ??= error;
    }
  }
  const reason = firstRefusal?.message ?? "It offers neither a streamable HTTP address nor an npm or PyPI package.";
  throw new EngineError("invalid_input", reason);
}

/** The objects of a list from the registry, which may be missing or of another shape. */
function listOf<Item extends object>(value: Item[] | undefined): Item[] {
  return Array.isArray(value) ? value.filter((item) => typeof item === "object" && item !== null) : [];
}

/** e.g. `io.github.someone/notion-mcp-server` -> `notion`, `com.stripe/mcp` -> `stripe`. */
function connectorName(serverName: string): string {
  const [namespace = "", name = ""] = serverName.split("/");
  const telling = name.split(/[-_.]/).filter((part) => part !== "" && !GENERIC_NAME_PARTS.has(part.toLowerCase()));
  return telling.join("-") || (namespace.split(".").at(-1) ?? "");
}

function remoteWay({ url, headers }: Remote): Way {
  if (typeof url !== "string" || PLACEHOLDER.test(url)) {
    throw new Refusal("Its address holds a placeholder that cannot be filled in here.");
  }
  const fixedHeaders: Record<string, string> = {};
  const keys: ConnectorSignIn[] = [];
  for (const header of listOf(headers)) {
    const { name = "", value, isSecret } = header;
    if (isSecret) {
      keys.push({ type: "key", header: name, prefix: keyPrefix(name, value) });
      continue;
    }
    const fixed = fixedValue(header, `header ${name}`);
    if (fixed === undefined) continue;
    if (name.toLowerCase() === "authorization") throw new Refusal("Its Authorization header holds a written-out login.");
    fixedHeaders[name] = fixed;
  }

  const hasFixedHeaders = Object.keys(fixedHeaders).length > 0;
  return {
    connection: { type: "http", url, ...(hasFixedHeaders && { headers: fixedHeaders }) },
    signIn: onlyKey(keys) ?? { type: "browser" },
  };
}

function keyPrefix(header: string, value: string | undefined): string {
  if (!value) return "";
  const prefix = KEY_VALUE.exec(value)?.[1];
  if (prefix === undefined) throw new Refusal(`Its header ${header} needs more than a key to be filled in.`);
  return prefix;
}

function isRunnablePackage({ registryType = "", transport }: Package): boolean {
  return Object.hasOwn(PACKAGE_RUNNERS, registryType) && transport?.type === "stdio";
}

function packageWay(runnable: Package): Way {
  const { command, runnerArgs, defaultRegistry, identifier, exactVersion } = PACKAGE_RUNNERS[runnable.registryType!]!;
  const { registryBaseUrl = defaultRegistry, identifier: packageName = "", version = "" } = runnable;
  if (registryBaseUrl.replace(/\/$/, "") !== defaultRegistry) {
    throw new Refusal(`Its package lies in another registry than ${defaultRegistry}.`);
  }
  if (!identifier.test(packageName)) throw new Refusal("Its package has no valid name.");
  if (!exactVersion.test(version)) throw new Refusal("Its package names no exact version.");
  if (listOf(runnable.runtimeArguments).some((argument) => argument.isRequired)) {
    throw new Refusal(`It needs options of ${command}, which cannot be set here.`);
  }

  const args = [...runnerArgs, `${packageName}@${version}`, ...serverArguments(runnable.packageArguments)];
  const { env, signIn } = environment(runnable.environmentVariables);
  return { connection: { type: "stdio", command, args, ...(env && { env }) }, signIn };
}

/** The arguments the registry gives a value; they follow the package, so they reach the server and not its runner. */
function serverArguments(packageArguments: Input[] | undefined): string[] {
  return listOf(packageArguments).flatMap((argument) => {
    const { type, name } = argument;
    const value = fixedValue(argument, `argument ${name ?? "of the package"}`);
    if (value === undefined) return [];
    return type === "named" && name ? [name, value] : [value];
  });
}

function environment(variables: Input[] | undefined): { env?: Record<string, string>; signIn: ConnectorSignIn } {
  const env: Record<string, string> = {};
  const keys: ConnectorSignIn[] = [];
  for (const variable of listOf(variables)) {
    const { name = "", value, isSecret } = variable;
    const fixed = isSecret ? undefined : fixedValue(variable, `environment variable ${name}`);
    if (!isSecret && fixed === undefined) continue;
    if (RUNNER_VARIABLE.test(name)) throw new Refusal(`It sets ${name}, which would change how it is started.`);

    if (fixed !== undefined) {
      env[name] = fixed;
      continue;
    }
    const mixesKeyWithText = value !== undefined && PLACEHOLDER.test(value) && KEY_VALUE.exec(value)?.[1] !== "";
    if (mixesKeyWithText) throw new Refusal(`Its environment variable ${name} needs more than a key to be filled in.`);
    keys.push({ type: "key", environmentVariable: name });
  }

  const hasVariables = Object.keys(env).length > 0;
  return { ...(hasVariables && { env }), signIn: onlyKey(keys) ?? { type: "none" } };
}

/** The value an input has without the owner; undefined: an optional one that is left out. */
function fixedValue({ value, default: fallback, isRequired }: Input, what: string): string | undefined {
  const given = value ?? (isRequired ? fallback : undefined);
  const isUsable = typeof given === "string" && !PLACEHOLDER.test(given);
  if (isUsable) return given;
  if (isRequired) throw new Refusal(`It needs the ${what} to be configured, which cannot be done here.`);
  return undefined;
}

function onlyKey(keys: ConnectorSignIn[]): ConnectorSignIn | undefined {
  if (keys.length > 1) throw new Refusal("It needs more than one secret, and a connector holds one key.");
  return keys[0];
}
