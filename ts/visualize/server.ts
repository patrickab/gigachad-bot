/**
 * The viewer's server: `startViewer` of the contract repo-map-visualize serves the page, its assets and the live document on loopback.
 *
 * - Routes are an exact match of the request URL in a table built once from the assets; anything else is 404.
 *   No file path is derived from a URL and no file is read while serving
 * - Change detection reads the document again in a loop, one read at a time, pausing at least `pollIntervalMs`
 *   and ten times the last read's duration; a differing JSON text becomes current and every event stream gets `reload`
 * - A failing read keeps the current document and reports each distinct message once on stderr
 * - stop() ends the event streams, the loop and the listener; a read in flight then broadcasts nothing
 * - Takes the assets as a value and the document from graph.ts; never imports the page, the client or the loader
 * - The fixed-route handler and the listen with port retry are adapted from OpenWiki (src/visualize/server.ts), MIT,
 *   licence text in ts/visualize/vendor/LICENSE.openwiki.txt
 */
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { StoreOptions } from "../index.ts";
import { readMapGraph } from "./graph.ts";
import type { ViewerAssets } from "./types.ts";

const HOST = "127.0.0.1";
/** Ports tried after the preferred one when it is taken. */
const FOLLOWING_PORT_ATTEMPTS = 20;
const DEFAULT_POLL_INTERVAL_MS = 1000;
/** Pause at least this many times the last read's duration, so reading costs a bounded share of one core. */
const READ_DURATION_PAUSE_FACTOR = 10;
const RELOAD_EVENT = "event: reload\ndata: 1\n\n";

export interface ViewerOptions {
  repositoryDir: string;
  /** Preferred port; when it is taken, the next free one of the 20 following. */
  port: number;
  assets: ViewerAssets;
  storeOptions?: Partial<StoreOptions>;
  /** Shortest pause between two reads of the repository; default 1000. */
  pollIntervalMs?: number;
}

export interface Viewer {
  /** `http://127.0.0.1:<bound port>/` */
  url: string;
  /** Ends the event streams, the reading and the listener; afterwards nothing keeps the process alive. */
  stop(): Promise<void>;
}

type RouteHandler = (request: IncomingMessage, response: ServerResponse) => void;

function textRoute(contentType: string, body: () => string): RouteHandler {
  return (_request, response) => {
    response.writeHead(200, { "content-type": `${contentType}; charset=utf-8` });
    response.end(body());
  };
}

function vendorContentType(name: string): string {
  return name.endsWith(".js") ? "text/javascript" : "text/plain";
}

/** The route table: every URL the server answers, built once. */
function routeTable(assets: ViewerAssets, currentDocument: () => string, openEventStream: RouteHandler): Map<string, RouteHandler> {
  const pageRoute = textRoute("text/html", () => assets.page);
  const routes = new Map<string, RouteHandler>([
    ["/", pageRoute],
    ["/index.html", pageRoute],
    ["/client.js", textRoute("text/javascript", () => assets.clientJs)],
    ["/styles.css", textRoute("text/css", () => assets.stylesCss)],
    ["/api/graph", textRoute("application/json", currentDocument)],
    ["/events", openEventStream],
  ]);
  for (const [name, text] of Object.entries(assets.vendor)) {
    routes.set(`/vendor/${name}`, textRoute(vendorContentType(name), () => text));
  }
  return routes;
}

function answerNotFound(response: ServerResponse): void {
  response.writeHead(404, { "content-type": "text/plain; charset=utf-8" });
  response.end("Not found");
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

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Read the document, then serve it until stop(); rejects when the first read fails or no port is free. */
export async function startViewer(options: ViewerOptions): Promise<Viewer> {
  const { repositoryDir, storeOptions, assets } = options;
  const pollIntervalMs = options.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS;
  const readDocument = async (): Promise<string> => JSON.stringify(await readMapGraph(repositoryDir, storeOptions));

  let currentDocument = await readDocument();
  const eventStreams = new Set<ServerResponse>();
  const reportedMessages = new Set<string>();
  let isStopped = false;
  let pauseTimer: ReturnType<typeof setTimeout> | undefined;
  let readInFlight: Promise<void> | undefined;

  const openEventStream: RouteHandler = (request, response) => {
    response.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache", connection: "keep-alive" });
    response.write("retry: 2000\n\n");
    eventStreams.add(response);
    request.on("close", () => eventStreams.delete(response));
  };

  const updateDocument = (document: string): void => {
    if (document === currentDocument) return;
    currentDocument = document;
    for (const eventStream of eventStreams) eventStream.write(RELOAD_EVENT);
  };

  const reportReadFailure = (error: unknown): void => {
    const message = errorMessage(error);
    if (reportedMessages.has(message)) return;
    reportedMessages.add(message);
    process.stderr.write(`repo-map: ${message}\n`);
  };

  const readAgain = async (): Promise<void> => {
    const startedAt = performance.now();
    try {
      const document = await readDocument();
      if (!isStopped) updateDocument(document);
    } catch (error) {
      if (!isStopped) reportReadFailure(error);
    }
    const readDurationMs = performance.now() - startedAt;
    schedulePause(readDurationMs);
  };

  const schedulePause = (lastReadDurationMs: number): void => {
    if (isStopped) return;
    const pauseMs = Math.max(pollIntervalMs, READ_DURATION_PAUSE_FACTOR * lastReadDurationMs);
    pauseTimer = setTimeout(() => {
      readInFlight = readAgain();
    }, pauseMs);
  };

  const routes = routeTable(assets, () => currentDocument, openEventStream);
  const server = createServer((request, response) => {
    const route = routes.get(request.url ?? "");
    if (route === undefined) answerNotFound(response);
    else route(request, response);
  });
  const boundPort = await listen(server, options.port);
  schedulePause(0);

  const stop = async (): Promise<void> => {
    isStopped = true;
    clearTimeout(pauseTimer);
    for (const eventStream of eventStreams) eventStream.end();
    eventStreams.clear();
    await Promise.all([closeServer(server), readInFlight]);
  };

  return { url: `http://${HOST}:${boundPort}/`, stop };
}
