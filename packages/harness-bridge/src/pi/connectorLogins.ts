// The connector logins of Pi (contract `wave-agent-library-specification-237`): `ConnectorLogins` for the program that
// embeds harness-bridge and, inside `src/pi`, `ConnectorCredentials` for using a login.
// - One login per connector name and address in Pi's `mcp-auth.json`, shared with every session and a Pi in a terminal.
//   Nothing is cached: each call reads the file, so a login changed elsewhere counts at once.
// - `expired` is an entry without a usable access token: Pi drops the tokens a service refuses to renew, and
//   `endRefusedLogin` marks the refusals Pi leaves as they are. A Pi in a terminal leaves such an entry also when its
//   first sign-in was given up.
// - A renewal that fails for a passing reason (no network, a server error) changes nothing in the file. A final OAuth
//   code is final whatever its status, and so is a 4xx answer of the token endpoint without a code.
// Works with `mcpAuthFile.ts` (the file and its locks) and `connectorSignIn.ts` (asking the owner). Pi's MCP package
// loads with the first use, never with the import: every engine client imports this module through `harness-bridge/pi`.
import type { McpOAuthState } from "@earendil-works/pi-mcp/oauth";
import {
  EngineError,
  piAgentDir,
  SignInRefused,
  type Connector,
  type ConnectorLogins,
  type McpServer,
  type SignInInteraction,
} from "harness-bridge";

import { fetchOrUnreachable, PI_CLIENT, signInWithBrowser, signInWithKey, Unreachable } from "./connectorSignIn";
import { isPlainObject, parsedJson } from "../values";
import { loginKey, McpAuthFile } from "./mcpAuthFile";

/** Uses the logins of the harness for a server with `signIn`. Internal to src/pi. */
export type ConnectorCredentials = {
  /**
   * Sends one request to the http server's `url` with its own `headers`, the caller's, and its login: renewed when due, and
   * renewed and repeated once after a 401. Without a login it goes out without one. The server's answer comes back
   * unread, so that streams pass through; when the login cannot be renewed, that is the server's 401.
   */
  fetch(server: McpServer, request: ConnectorRequest): Promise<Response>;
  /** The environment variables a stdio server's key fills; none without a login. */
  environment(server: McpServer): Promise<Record<string, string>>;
};

type ConnectorRequest = { method: string; headers: Headers; body?: string; signal?: AbortSignal };
type HttpServer = Extract<McpServer, { url: string }>;

const UNAUTHORIZED = 401;

const FIRST_CLIENT_ERROR = 400;
const REQUEST_TIMEOUT = 408;
const TOO_EARLY = 425;
const TOO_MANY_REQUESTS = 429;
const FIRST_SERVER_ERROR = 500;

/** OAuth's codes that refuse for good, also when sent with a status that would pass. */
const FINAL_RENEWAL_ERRORS = new Set(["invalid_client", "invalid_grant", "unauthorized_client"]);
/** Stands for a refusal that names no code, which Pi would take as passing. */
const UNNAMED_REFUSAL = "refused_without_code";

/**
 * Error codes of a renewal that may work later. Any other refuses it for good: services have codes of their own for a
 * dead refresh token, such as GitHub's `bad_refresh_token`.
 */
const PASSING_RENEWAL_ERRORS = new Set([
  "internal_error",
  "rate_limit_exceeded",
  "rate_limited",
  "ratelimited",
  "request_timeout",
  "server_error",
  "service_unavailable",
  "slow_down",
  "temporarily_unavailable",
  "too_many_requests",
]);

/** `agentDir`: the user's Pi agent dir, default `piAgentDir()`. */
export function piConnectorLogins({ agentDir = piAgentDir() }: { agentDir?: string } = {}): ConnectorLogins & ConnectorCredentials {
  const file = new McpAuthFile(agentDir);

  async function storeLogin(connector: Connector, login: McpOAuthState, signal: AbortSignal): Promise<void> {
    const key = await loginKey(connector.name, connector.connection);
    try {
      await file.withRenewalLock(key, async () => {
        signal.throwIfAborted();
        await file.save(key, login);
      });
    } catch {
      signal.throwIfAborted();
      throw new SignInRefused("The login could not be saved. The one stored before is unchanged");
    }
  }

  async function storedKey(server: McpServer): Promise<string | undefined> {
    const login = await file.load(await loginKey(server.name, server));
    return login?.tokens?.access_token;
  }

  async function fetchWithTokens(server: HttpServer, request: ConnectorRequest): Promise<Response> {
    const { createMcpAuthProvider } = await import("@earendil-works/pi-mcp/oauth");
    const key = await loginKey(server.name, server);
    const provider = createMcpAuthProvider({
      serverUrl: server.url,
      store: file.storeOf(key),
      settings: () => ({}),
      onChallenge: () => {},
      fetch: fetchForRenewal,
      ...PI_CLIENT,
    });

    const token = await provider.token();
    const response = await send(server, request, bearerHeader(token));
    if (response.status !== UNAUTHORIZED) return response;
    try {
      await provider.onUnauthorized?.({ response, serverUrl: new URL(server.url), fetch: fetchForRenewal, token });
    } catch (cause) {
      await endRefusedLogin(key, token, cause);
      return response;
    }
    await response.body?.cancel();
    return send(server, request, bearerHeader(await provider.token()));
  }

  /**
   * Makes the login count as expired when `cause` says that only the owner can renew it: the service refused for good,
   * or it gave no refresh token. A login that changed since `token` was sent stays as it is.
   */
  async function endRefusedLogin(key: string, token: string | undefined, cause: unknown): Promise<void> {
    const { McpOAuthAuthorizationRequiredError, OAuthError } = await import("@earendil-works/pi-mcp/oauth");
    const isRefusedForGood = cause instanceof OAuthError && !PASSING_RENEWAL_ERRORS.has(cause.code);
    const isNotRenewed = cause instanceof McpOAuthAuthorizationRequiredError;
    if (!isRefusedForGood && !isNotRenewed) return;

    await file.withRenewalLock(key, async () => {
      const login = await file.load(key);
      if (!login?.tokens || login.tokens.access_token !== token) return;
      const { refresh_token: refreshToken, ...tokens } = login.tokens;
      if (refreshToken && !isRefusedForGood) return;
      await file.save(key, { ...login, tokens, tokensExpireAt: Date.now() });
    });
  }

  return {
    async state(connector) {
      const login = await file.load(await loginKey(connector.name, connector.connection));
      if (!login) return "signed_out";
      return isUsable(login) ? "signed_in" : "expired";
    },

    async signIn(connector, interaction) {
      const login = await newLogin(connector, interaction);
      await storeLogin(connector, login, interaction.signal);
    },

    async signOut(connector) {
      const key = await loginKey(connector.name, connector.connection);
      await file.withRenewalLock(key, () => file.remove(key));
    },

    async fetch(server, request) {
      if (!("url" in server)) throw new EngineError("invalid_input", `The connector ${server.name} is not reached over http`);
      const { signIn } = server;
      if (signIn?.type === "browser") return fetchWithTokens(server, request);
      if (signIn?.type !== "key" || !("header" in signIn)) return send(server, request, {});
      const key = await storedKey(server);
      return send(server, request, key === undefined ? {} : { [signIn.header]: `${signIn.prefix}${key}` });
    },

    async environment(server) {
      const { signIn } = server;
      if (signIn?.type !== "key" || !("environmentVariable" in signIn)) return {};
      const key = await storedKey(server);
      return key === undefined ? {} : { [signIn.environmentVariable]: key };
    },
  };
}

async function newLogin(connector: Connector, interaction: SignInInteraction): Promise<McpOAuthState> {
  const { connection, signIn } = connector;
  if (signIn.type === "key") return signInWithKey(connector, interaction);
  if (signIn.type === "browser" && connection.type === "http") return signInWithBrowser(connector, connection.url, signIn, interaction);
  throw new EngineError("invalid_input", `The connector ${connector.name} has no sign-in`);
}

/**
 * Judges the answers of the token endpoint, the one address a renewal POSTs to: an overloaded or failing service counts
 * as unreachable unless it names a final code, and a refusal without a code as final. Discovery answers stay Pi's to read.
 */
async function fetchForRenewal(input: string | URL, init?: RequestInit): Promise<Response> {
  const response = await fetchOrUnreachable(input, init);
  const { status } = response;
  if (init?.method !== "POST" || status < FIRST_CLIENT_ERROR) return response;

  const errorCode = await oauthErrorCode(response.clone());
  const isOverloadedOrFailing = status === TOO_MANY_REQUESTS || status >= FIRST_SERVER_ERROR;
  if (isOverloadedOrFailing) {
    if (errorCode !== undefined && FINAL_RENEWAL_ERRORS.has(errorCode)) return response;
    await response.body?.cancel();
    throw new Unreachable("The service cannot answer now");
  }
  const isAskedToRetry = status === REQUEST_TIMEOUT || status === TOO_EARLY;
  if (errorCode !== undefined || isAskedToRetry) return response;
  await response.body?.cancel();
  return Response.json({ error: UNNAMED_REFUSAL }, { status });
}

async function oauthErrorCode(response: Response): Promise<string | undefined> {
  const body = parsedJson(await response.text());
  return isPlainObject(body) && typeof body.error === "string" ? body.error : undefined;
}

function isUsable({ tokens, tokensExpireAt }: McpOAuthState): boolean {
  const hasEnded = tokensExpireAt !== undefined && tokensExpireAt <= Date.now();
  return Boolean(tokens?.access_token) && (!hasEnded || Boolean(tokens?.refresh_token));
}

function bearerHeader(token: string | undefined): Record<string, string> {
  return token === undefined ? {} : { authorization: `Bearer ${token}` };
}

/** `login` wins over the server's own headers, and those over the caller's. */
function send(server: HttpServer, { method, headers, body, signal }: ConnectorRequest, login: Record<string, string>): Promise<Response> {
  const sentHeaders = new Headers(headers);
  for (const [name, value] of Object.entries({ ...server.headers, ...login })) sentHeaders.set(name, value);
  return fetch(server.url, { method, headers: sentHeaders, body, signal });
}
