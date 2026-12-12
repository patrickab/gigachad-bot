/**
 * The viewer's server: `startViewer` of the contract repo-map-viewer serves the page, its assets and every known repository on loopback.
 *
 * - Routes are an exact match of the request's path (the URL before "?") in a table built once from the assets;
 *   anything else is 404. No file path is derived from a URL and no asset file is read while serving
 * - /api/repositories lists and /api/graph?repository=<name> reads at the moment of the request: no state of a
 *   repository between requests, no loop, no timer, so an idle server reads nothing and a new or changed repository
 *   needs no restart. The page detects changes by fetching again (graphOf's JSON is deterministic)
 * - /api/graph: a missing parameter, an unknown or unavailable name is 404 (RepositoryNotFoundError of graph.ts),
 *   any other read failure 500; each with a text/plain message. Requests are independent of each other
 * - Takes the assets as a value and the documents from graph.ts; never imports the page, the client or the loader
 * - The fixed-route handler and the listen with port retry are adapted from OpenWiki (src/visualize/server.ts), MIT,
 *   licence text in ts/visualize/vendor/LICENSE.openwiki.txt
 */
import { createServer, type Server, type ServerResponse } from "node:http";
import { listRepositories } from "../index.ts";
import { readRepositoryGraph, RepositoryNotFoundError } from "./graph.ts";
import type { ViewerAssets } from "./types.ts";

const HOST = "127.0.0.1";
/** Ports tried after the preferred one when it is taken. */
const FOLLOWING_PORT_ATTEMPTS = 20;
const REPOSITORY_PARAMETER = "repository";

export interface ViewerOptions {
  /** Preferred port; when it is taken, the next free one of the 20 following. */
  port: number;
  assets: ViewerAssets;
  /** The memory-store root whose repositories are served; default memory-store's. */
  root?: string;
}

export interface Viewer {
  /** `http://127.0.0.1:<bound port>/` */
  url: string;
  /** Ends the listener and its connections; afterwards the port is free and no timer of the viewer is pending. */
  stop(): Promise<void>;
}

type RouteHandler = (query: URLSearchParams, response: ServerResponse) => void | Promise<void>;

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

/** GET /api/graph?repository=<name>: the repository's document, read now. */
function graphRoute(root: string | undefined): RouteHandler {
  return async (query, response) => {
    const name = query.get(REPOSITORY_PARAMETER);
    if (name === null) {
      answer(response, 404, "text/plain", `missing the parameter "${REPOSITORY_PARAMETER}"`);
      return;
    }
    try {
      answer(response, 200, "application/json", JSON.stringify(await readRepositoryGraph(name, root)));
    } catch (error) {
      const status = error instanceof RepositoryNotFoundError ? 404 : 500;
      answer(response, status, "text/plain", errorMessage(error));
    }
  };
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
  const routes = new Map<string, RouteHandler>([
    ["/", pageRoute],
    ["/index.html", pageRoute],
    ["/client.js", textRoute("text/javascript", assets.clientJs)],
    ["/styles.css", textRoute("text/css", assets.stylesCss)],
    ["/api/repositories", repositoriesRoute(root)],
    ["/api/graph", graphRoute(root)],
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

function listenOnce(server: Server, port: number): Promise<void> {
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, HOST, () => {
      server.removeListener("error", reject);
      resolve();
    });
  });
}

/** Listen on `preferredPort` or the first free one of the following; answer the bound port. */
async function listen(server: Server, preferredPort: number): Promise<number> {
  const lastPort = preferredPort + FOLLOWING_PORT_ATTEMPTS;
  for (let port = preferredPort; ; port++) {
    try {
      await listenOnce(server, port);
      return port;
    } catch (error) {
      if (!isPortTaken(error) || port === lastPort) throw error;
    }
  }
}

function closeServer(server: Server): Promise<void> {
  return new Promise((resolve, reject) => {
    server.close((error) => (error ? reject(error) : resolve()));
    server.closeAllConnections();
  });
}

/** Serve the viewer until stop(); rejects only when no port is free. */
export async function startViewer(options: ViewerOptions): Promise<Viewer> {
  const routes = routeTable(options.assets, options.root);
  const server = createServer((request, response) => {
    const { path, query } = splitRequestTarget(request.url ?? "");
    const route = routes.get(path);
    if (route === undefined) answerNotFound(response);
    else void route(query, response);
  });
  const boundPort = await listen(server, options.port);
  return { url: `http://${HOST}:${boundPort}/`, stop: () => closeServer(server) };
}
