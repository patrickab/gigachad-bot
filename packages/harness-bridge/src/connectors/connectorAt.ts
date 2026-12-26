// Makes a connector from an address alone (contract `connectors`): asks the server there who it is and how it signs in.
// - A 401 alone says little. A browser sign-in is one whose OAuth metadata can be read; what is left is a key, unless the
//   refusal is that of a web page
// - The MCP SDK is imported at the first call, as in `serverSignIn.ts`, so that the main entry stays light
// - The server's own words reach people and agents: they are kept to one short line
// Works with `serverSignIn.ts` (the first question to the server) and `connector.ts` (the check of the result).
import type { AuthorizationServerMetadata, OAuthProtectedResourceMetadata } from "@modelcontextprotocol/sdk/shared/auth.js";
import { EngineError } from "../contract";
import { parseConnector, type Connector, type ConnectorSignIn } from "./connector";
import { askServer, noServerAt } from "./serverSignIn";

/** Leaves time for the sign-in questions after the server's own answer, which `askServer` limits to 10 s. */
const LIMIT_MS = 15_000;
const LONGEST_LABEL = 60;
const LONGEST_DESCRIPTION = 300;
/** Parts of a host name that say nothing about the service. */
const GENERIC_HOST_PARTS = ["www", "mcp", "api"];
/** Challenges by which a browser asks for a password; MCP servers use `Bearer`. */
const WEB_PAGE_CHALLENGES = ["basic", "digest", "negotiate", "ntlm"];
/** What MCP servers with a key take; a refusal does not name another header. */
const KEY_SIGN_IN: ConnectorSignIn = { type: "key", header: "Authorization", prefix: "Bearer " };

type SignInAnswer = { signIn: ConnectorSignIn; serviceName?: string };

/**
 * A connector ready to install for the MCP server at `url`.
 *
 * - Rejects with `EngineError` `invalid_input` for a bad address or name, `unavailable` when no MCP server answers or its
 *   sign-in service does not, or with `signal`'s abort
 * - `name` defaults to one made from the address
 */
export async function connectorAt(input: { url: string; name?: string }, signal?: AbortSignal): Promise<Connector> {
  const draft = draftOf(input);
  const limit = AbortSignal.timeout(LIMIT_MS);
  const ending = signal === undefined ? limit : AbortSignal.any([limit, signal]);
  try {
    return await completed(draft, input.url.trim(), ending);
  } catch (cause) {
    signal?.throwIfAborted();
    if (limit.aborted) throw signInUnavailable(input.url);
    throw cause;
  }
}

/** What the address alone tells; checked before anything goes over the network. */
function draftOf(input: { url: string; name?: string }): Connector {
  const url = input.url.trim();
  const words = URL.canParse(url) ? serviceWords(new URL(url).hostname) : ["unknown"];
  const draft = parseConnector({
    name: input.name ?? words.join("-"),
    label: words.map((word) => word.charAt(0).toUpperCase() + word.slice(1)).join(" "),
    description: "",
    connection: { type: "http", url },
    signIn: { type: "none" },
  });
  const { username, password } = new URL(url);
  const holdsLogin = username !== "" || password !== "";
  if (holdsLogin) throw new EngineError("invalid_input", "The address of a connector must not hold a user name or password");
  return draft;
}

/** `mcp.notion.com` -> `notion`, `docs.mcp.cloudflare.com` -> `docs`, `cloudflare`; an IP address stays whole. */
function serviceWords(hostname: string): string[] {
  const parts = hostname.split(/[^A-Za-z0-9-]+/).filter((part) => part !== "");
  const isIpAddress = hostname.startsWith("[") || /^[\d.]+$/.test(hostname);
  if (isIpAddress || parts.length === 1) return [parts.join("-")];
  const serviceParts = parts.slice(0, -1).filter((part) => !GENERIC_HOST_PARTS.includes(part));
  return serviceParts.length > 0 ? serviceParts : parts;
}

async function completed(draft: Connector, url: string, signal: AbortSignal): Promise<Connector> {
  const { introduction, refusal } = await askServer({ url }, signal);
  const { signIn, serviceName }: SignInAnswer =
    refusal === null ? { signIn: { type: "none" } } : await signInAfter(refusal, url, signal);

  const toldLabel = shortLine(introduction?.title ?? introduction?.name ?? serviceName ?? "", LONGEST_LABEL);
  return parseConnector({
    ...draft,
    label: toldLabel || draft.label,
    description: shortLine(introduction?.description ?? "", LONGEST_DESCRIPTION),
    signIn,
  });
}

async function signInAfter(refusal: Response, url: string, signal: AbortSignal): Promise<SignInAnswer> {
  const { extractWWWAuthenticateParams } = await import("@modelcontextprotocol/sdk/client/auth.js");
  const { resourceMetadataUrl } = extractWWWAuthenticateParams(refusal);
  const resource = await resourceMetadata(url, resourceMetadataUrl, signal);
  if (resource === undefined && isWebPageRefusal(refusal)) throw noServerAt(url);

  const serviceName = resource?.resource_name;
  const namedService = resource?.authorization_servers?.[0];
  // Without a named one, the server's own origin is asked, as older MCP servers expect.
  const service = await authorizationMetadata(namedService ?? new URL("/", url).href, signal);
  if (service !== undefined) return { signIn: browserSignIn(service), serviceName };

  const isBrowserSignInAnnounced = namedService !== undefined || (resource === undefined && resourceMetadataUrl !== undefined);
  if (isBrowserSignInAnnounced) throw signInUnavailable(url);
  return { signIn: KEY_SIGN_IN, serviceName };
}

function isWebPageRefusal(refusal: Response): boolean {
  const challenge = refusal.headers.get("www-authenticate")?.trim().split(/\s+/)[0]?.toLowerCase() ?? "";
  const isHtml = refusal.headers.get("content-type")?.includes("text/html") ?? false;
  return WEB_PAGE_CHALLENGES.includes(challenge) || (isHtml && challenge !== "bearer");
}

function browserSignIn(service: AuthorizationServerMetadata): ConnectorSignIn {
  const canRegister = service.registration_endpoint !== undefined;
  // A client that names itself by its metadata document has no secret, so the service must take clients without one.
  const takesClientDocument =
    service.client_id_metadata_document_supported === true &&
    service.token_endpoint_auth_methods_supported?.includes("none") === true;
  return canRegister || takesClientDocument ? { type: "browser" } : { type: "browser", ownClient: {} };
}

/** undefined: the server has none that can be read. */
async function resourceMetadata(
  url: string,
  metadataUrl: URL | undefined,
  signal: AbortSignal,
): Promise<OAuthProtectedResourceMetadata | undefined> {
  const { discoverOAuthProtectedResourceMetadata } = await import("@modelcontextprotocol/sdk/client/auth.js");
  const reading = discoverOAuthProtectedResourceMetadata(url, { resourceMetadataUrl: metadataUrl }, fetchUntil(signal));
  return readOrNone(reading, signal);
}

/** undefined: there is no authorization server, or its metadata cannot be read. */
async function authorizationMetadata(serviceUrl: string, signal: AbortSignal): Promise<AuthorizationServerMetadata | undefined> {
  const { discoverAuthorizationServerMetadata } = await import("@modelcontextprotocol/sdk/client/auth.js");
  return readOrNone(discoverAuthorizationServerMetadata(serviceUrl, { fetchFn: fetchUntil(signal) }), signal);
}

/** Many servers answer the metadata addresses with a page or an error of their own: that means none, an abort does not. */
async function readOrNone<Metadata>(reading: Promise<Metadata>, signal: AbortSignal): Promise<Metadata | undefined> {
  try {
    return await reading;
  } catch {
    signal.throwIfAborted();
    return undefined;
  }
}

function fetchUntil(signal: AbortSignal): (url: string | URL, init?: RequestInit) => Promise<Response> {
  return (url, init) => fetch(url, { ...init, signal });
}

function signInUnavailable(url: string): EngineError {
  return new EngineError("unavailable", `The server at ${new URL(url).host} does not say how to sign in to it`);
}

function shortLine(text: string, longest: number): string {
  const line = text.replace(/\s+/g, " ").trim();
  return line.length > longest ? `${line.slice(0, longest - 1).trimEnd()}…` : line;
}
