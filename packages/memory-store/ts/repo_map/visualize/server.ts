/**
 * The viewer's server: `startViewer` of the contract repo-map-viewer serves the page, its assets and every known repository.
 *
 * - Binds 127.0.0.1 unless `host` names another IP address literal or `localhost`; anything else, or an address the
 *   machine cannot bind, rejects before serving
 * - Every request first passes the Host check (`isAllowedHost`, against DNS rebinding): a refused one is 403 and reads
 *   nothing. No authentication: a non-loopback bind serves every machine that reaches it
 * - `allowedHosts` (contract explorer-host-allowlist) adds DNS names a local reverse proxy forwards: each matches the
 *   Host header's name case-insensitively with any port or none; it never removes a name nor disables the check. An
 *   invalid entry rejects before binding; `isValidAllowedHost` is the one rule, shared with ts/cli/visualize.ts
 * - Routes are an exact match of the request's path (the URL before "?") in a table built once from the assets;
 *   anything else is 404. No file path is derived from a URL and no asset file is read while serving
 * - /api/repositories lists and the document routes read or check at the moment of the request: no loop, no timer,
 *   so an idle server reads nothing and a new or changed repository needs no restart. The page detects changes by
 *   asking for the graph again
 * - /api/graph and /api/summary answers carry the repository's revision as the ETag; a request naming it in
 *   If-None-Match is answered 304 without building the document
 * - /api/summary?repository=<name> answers what the start page shows of a repository, so it loads no graph
 * - /api/graph?repository=<name>, /api/page?repository=<name>&node=<id> and /api/search-index?repository=<name>
 *   (contract explorer-api) answer from the viewer's one RepositoryReader of graph.ts: the last snapshot of the
 *   repository while a check at the request shows it unchanged, else a fresh read; the node id only selects a view of
 *   the read map, never joined into a path
 * - /api/graph, /api/summary, /api/page, /api/search-index: a missing parameter, an unknown or unavailable name and an unknown node
 *   are 404 (RepositoryNotFoundError, NodeNotFoundError of graph.ts), any other read failure 500; each with a
 *   text/plain message
 * - Takes the assets as a value and the documents from graph.ts; never imports the page, the client or the loader
 * - The fixed-route handler and the listen with port retry are adapted from OpenWiki (src/visualize/server.ts), MIT,
 *   licence text in ts/visualize/vendor/LICENSE.openwiki.txt
 */
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { isIP, type AddressInfo } from "node:net";
import { listRepositories } from "../index.ts";
import { createRepositoryReader, NodeNotFoundError, RepositoryNotFoundError, type RepositoryReader } from "./graph.ts";
import type { ViewerAssets } from "./types.ts";

const DEFAULT_HOST = "127.0.0.1";
const LOCALHOST = "localhost";
/** Host names a loopback bind answers besides its own address, as `URL.hostname` writes them. */
const LOOPBACK_HOST_NAMES = [LOCALHOST, "127.0.0.1", "[::1]"];
const UNSPECIFIED_ADDRESSES = new Set(["0.0.0.0", "::"]);
/** A host name or address literal with an optional port; refuses userinfo and paths `URL` would read past. */
const HOST_HEADER_PATTERN = /^[A-Za-z0-9.:[\]-]+$/;
/** A DNS host name: labels of ASCII letters, digits and hyphens joined by single dots. */
const ALLOWED_HOST_PATTERN = /^[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*$/;
/** Ports tried after the preferred one when it is taken. */
const FOLLOWING_PORT_ATTEMPTS = 20;
const REPOSITORY_PARAMETER = "repository";
const NODE_PARAMETER = "node";

export interface ViewerOptions {
  /** Preferred port; when it is taken, the next free one of the 20 following. */
  port: number;
  /** The address to bind: an IP address literal or `localhost`; default 127.0.0.1. */
  host?: string;
  assets: ViewerAssets;
  /** The memory-store root whose repositories are served; default memory-store's. */
  root?: string;
  /** DNS host names answered besides the bound address and the loopback names, with any port or none. */
  allowedHosts?: readonly string[];
}

export interface Viewer {
  /** `http://<bound address>:<bound port>/`, an IPv6 address bracketed */
  url: string;
  /** Whether the bound address is a loopback address, so no other machine reaches the viewer. */
  isLoopback: boolean;
  /** Ends the listener and its connections; afterwards the port is free and no timer of the viewer is pending. */
  stop(): Promise<void>;
}

type RouteHandler = (query: URLSearchParams, response: ServerResponse, request: IncomingMessage) => void | Promise<void>;

function answer(response: ServerResponse, status: number, contentType: string, body: string): void {
  response.writeHead(status, { "content-type": `${contentType}; charset=utf-8` });
  response.end(body);
}

function textRoute(contentType: string, body: string): RouteHandler {
  return (_query, response) => answer(response, 200, contentType, body);
}

function vendorContentType(name: string): string {
  return name.endsWith(".js") ? "text/javascript" : "text/plain";
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isNotFound(error: unknown): boolean {
  return error instanceof RepositoryNotFoundError || error instanceof NodeNotFoundError;
}

function answerDocument(response: ServerResponse, document: unknown): void {
  answer(response, 200, "application/json", JSON.stringify(document));
}

/**
 * A route that reads now what the query's `parameters` name and answers it with `respond`.
 *
 * - A missing parameter and a not-found read are 404, any other failure 500
 */
function documentRoute<Name extends string>(
  parameters: readonly Name[],
  respond: (values: Record<Name, string>, response: ServerResponse, request: IncomingMessage) => Promise<void>,
): RouteHandler {
  return async (query, response, request) => {
    const missingParameter = parameters.find((parameter) => query.get(parameter) === null);
    if (missingParameter !== undefined) {
      answer(response, 404, "text/plain", `missing the parameter "${missingParameter}"`);
      return;
    }
    const values = Object.fromEntries(parameters.map((parameter) => [parameter, query.get(parameter)!])) as Record<Name, string>;
    try {
      await respond(values, response, request);
    } catch (error) {
      answer(response, isNotFound(error) ? 404 : 500, "text/plain", errorMessage(error));
    }
  };
}

function heldRevisionOf(request: IncomingMessage): string | undefined {
  return request.headers["if-none-match"]?.replaceAll('"', "");
}

/** `document` under its revision, or 304 without a body when it is null: the request holds that revision. */
function answerRevisioned(response: ServerResponse, revision: string, document: object | null): void {
  response.setHeader("etag", `"${revision}"`);
  if (document === null) response.writeHead(304).end();
  else answerDocument(response, document);
}

/** GET /api/graph?repository=<name>: the repository's document, or 304 when the request holds its revision. */
function graphRoute(reader: RepositoryReader): RouteHandler {
  return documentRoute([REPOSITORY_PARAMETER], async (values, response, request) => {
    const { revision, graph } = await reader.graph(values.repository, heldRevisionOf(request));
    answerRevisioned(response, revision, graph);
  });
}

/** GET /api/summary?repository=<name>: the repository's overview line and file counts, or 304 as the graph's route. */
function summaryRoute(reader: RepositoryReader): RouteHandler {
  return documentRoute([REPOSITORY_PARAMETER], async (values, response, request) => {
    const { revision, summary } = await reader.summary(values.repository, heldRevisionOf(request));
    answerRevisioned(response, revision, summary);
  });
}

/** GET /api/page?repository=<name>&node=<id>: the page of one node. */
function nodePageRoute(reader: RepositoryReader): RouteHandler {
  return documentRoute([REPOSITORY_PARAMETER, NODE_PARAMETER], async (values, response) =>
    answerDocument(response, await reader.page(values.repository, values.node)),
  );
}

/** GET /api/search-index?repository=<name>: the repository's search index. */
function searchIndexRoute(reader: RepositoryReader): RouteHandler {
  return documentRoute([REPOSITORY_PARAMETER], async (values, response) =>
    answerDocument(response, await reader.searchIndex(values.repository)),
  );
}

/** GET /api/repositories: the listing, read now. */
function repositoriesRoute(root: string | undefined): RouteHandler {
  return async (_query, response) => {
    try {
      answer(response, 200, "application/json", JSON.stringify(await listRepositories({ root })));
    } catch (error) {
      answer(response, 500, "text/plain", errorMessage(error));
    }
  };
}

/** The route table: every path the server answers, built once. */
function routeTable(assets: ViewerAssets, root: string | undefined): Map<string, RouteHandler> {
  const pageRoute = textRoute("text/html", assets.page);
  const reader = createRepositoryReader(root);
  const routes = new Map<string, RouteHandler>([
    ["/", pageRoute],
    ["/index.html", pageRoute],
    ["/client.js", textRoute("text/javascript", assets.clientJs)],
    ["/styles.css", textRoute("text/css", assets.stylesCss)],
    ["/api/repositories", repositoriesRoute(root)],
    ["/api/graph", graphRoute(reader)],
    ["/api/summary", summaryRoute(reader)],
    ["/api/page", nodePageRoute(reader)],
    ["/api/search-index", searchIndexRoute(reader)],
  ]);
  for (const [name, text] of Object.entries(assets.vendor)) {
    routes.set(`/vendor/${name}`, textRoute(vendorContentType(name), text));
  }
  return routes;
}

/** The request target's path and query; the path is taken verbatim, never normalised. */
function splitRequestTarget(requestTarget: string): { path: string; query: URLSearchParams } {
  const queryStart = requestTarget.indexOf("?");
  if (queryStart === -1) return { path: requestTarget, query: new URLSearchParams() };
  return { path: requestTarget.slice(0, queryStart), query: new URLSearchParams(requestTarget.slice(queryStart + 1)) };
}

function answerNotFound(response: ServerResponse): void {
  answer(response, 404, "text/plain", "Not found");
}

function isPortTaken(error: unknown): boolean {
  return error instanceof Error && (error as NodeJS.ErrnoException).code === "EADDRINUSE";
}

function listenOnce(server: Server, host: string, port: number): Promise<void> {
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => {
      server.removeListener("error", reject);
      resolve();
    });
  });
}

/** Listen on `preferredPort` or the first free one of the following; answer the bound port. */
async function listen(server: Server, host: string, preferredPort: number): Promise<AddressInfo> {
  const lastPort = preferredPort + FOLLOWING_PORT_ATTEMPTS;
  for (let port = preferredPort; ; port++) {
    try {
      await listenOnce(server, host, port);
      return server.address() as AddressInfo;
    } catch (error) {
      if (!isPortTaken(error) || port === lastPort) throw new Error(`cannot listen on ${host}: ${errorMessage(error)}`);
    }
  }
}

function isValidHost(host: string): boolean {
  // A zone index ("fe80::1%eth0") has no form a browser's URL accepts
  const isAddressLiteral = isIP(host) !== 0 && !host.includes("%");
  return host === LOCALHOST || isAddressLiteral;
}

function isLoopbackAddress(address: string): boolean {
  return address === "::1" || address.startsWith("127.") || address.startsWith("::ffff:127.");
}

/** The address as the host of a URL: an IPv6 address bracketed. */
function urlHost(address: string): string {
  return isIP(address) === 6 ? `[${address}]` : address;
}

function unbracketed(hostname: string): string {
  return hostname.startsWith("[") ? hostname.slice(1, -1) : hostname;
}

/** The normalised host name and port of a Host header, null for a missing or malformed one. */
function parseHostHeader(hostHeader: string | undefined): { hostname: string; port: string } | null {
  if (hostHeader === undefined || !HOST_HEADER_PATTERN.test(hostHeader)) return null;
  const url = URL.parse(`http://${hostHeader}/`);
  return url === null ? null : { hostname: url.hostname, port: url.port };
}

/** Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`. */
export function isValidAllowedHost(entry: string): boolean {
  return ALLOWED_HOST_PATTERN.test(entry);
}

/**
 * Whether a request with `hostHeader` names the bound address and port, as a page loaded from it would, or one of
 * `allowedHostNames` (lower case) with any port.
 */
function isAllowedHost(
  hostHeader: string | undefined,
  bound: Pick<AddressInfo, "address" | "port">,
  allowedHostNames: ReadonlySet<string>,
): boolean {
  const requested = parseHostHeader(hostHeader);
  if (requested === null) return false;
  if (allowedHostNames.has(requested.hostname)) return true;
  if (requested.port !== String(bound.port)) return false;
  if (UNSPECIFIED_ADDRESSES.has(bound.address)) {
    const isAddressLiteral = isIP(unbracketed(requested.hostname)) !== 0;
    return requested.hostname === LOCALHOST || isAddressLiteral;
  }
  const boundHostname = new URL(`http://${urlHost(bound.address)}/`).hostname;
  const allowedHostnames = isLoopbackAddress(bound.address) ? [boundHostname, ...LOOPBACK_HOST_NAMES] : [boundHostname];
  return allowedHostnames.includes(requested.hostname);
}

function closeServer(server: Server): Promise<void> {
  return new Promise((resolve, reject) => {
    server.close((error) => (error ? reject(error) : resolve()));
    server.closeAllConnections();
  });
}

/**
 * Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no
 * free port.
 */
export async function startViewer(options: ViewerOptions): Promise<Viewer> {
  const host = options.host ?? DEFAULT_HOST;
  if (!isValidHost(host)) throw new Error(`host "${host}" is no IP address and not localhost`);
  const allowedHosts = options.allowedHosts ?? [];
  const invalidAllowedHost = allowedHosts.find((entry) => !isValidAllowedHost(entry));
  if (invalidAllowedHost !== undefined) {
    throw new Error(`allowed host "${invalidAllowedHost}" is no DNS host name (letters, digits, hyphens and dots)`);
  }
  // URL.hostname, which parseHostHeader answers, is lower case
  const allowedHostNames = new Set(allowedHosts.map((entry) => entry.toLowerCase()));
  const routes = routeTable(options.assets, options.root);
  const server = createServer((request, response) => {
    if (!isAllowedHost(request.headers.host, server.address() as AddressInfo, allowedHostNames)) {
      answer(response, 403, "text/plain", "Forbidden: the Host header names no address of this viewer");
      return;
    }
    const { path, query } = splitRequestTarget(request.url ?? "");
    const route = routes.get(path);
    if (route === undefined) answerNotFound(response);
    else void route(query, response, request);
  });
  const bound = await listen(server, host, options.port);
  return {
    url: `http://${urlHost(bound.address)}:${bound.port}/`,
    isLoopback: isLoopbackAddress(bound.address),
    stop: () => closeServer(server),
  };
}
