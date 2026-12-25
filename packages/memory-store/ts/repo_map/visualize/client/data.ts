/**
 * The one home of "static copy or served": the static copy's document, or GET requests to the server's API.
 *
 * - Static copy: `window.REPO_MAP_STATIC`, set by the sibling graph.js before the client runs; such a page never fetches
 * - Served page: every request is relative to the page (`./api/<route>`), parameters through encodeURIComponent, so the
 *   page works behind a proxy that mounts it under a path prefix
 * - Reads the document through `globalThis`, so this module also loads outside a browser (tests of app.ts)
 */
import type { KnownRepository } from "../../index.ts";
import { type RepositorySummary, summarizeGraph } from "../client-lib.ts";
import type { MapGraph, StaticDocument } from "../types.ts";

/** The static copy's document; undefined on the served page. */
export const staticDocument: StaticDocument | undefined = (globalThis as { REPO_MAP_STATIC?: StaticDocument }).REPO_MAP_STATIC;

/** GET `./api/<route>?<parameters>`. Served page only. */
function requestDocument(route: string, parameters: Record<string, string>, headers?: Record<string, string>): Promise<Response> {
  const query = Object.entries(parameters)
    .map(([name, value]) => `${encodeURIComponent(name)}=${encodeURIComponent(value)}`)
    .join("&");
  const url = `./api/${route}${query === "" ? "" : `?${query}`}`;
  return fetch(url, { headers });
}

/** The response's JSON; rejects with its text (or its status line) for a non-2xx answer. */
async function documentOf<T>(response: Response): Promise<T> {
  const text = await response.text();
  if (!response.ok) throw new Error(text === "" ? `${response.status} ${response.statusText}` : text);
  return JSON.parse(text) as T;
}

/** GET `./api/<route>?<parameters>` as JSON; rejects for a non-2xx answer. Served page only. */
export async function fetchDocument<T>(route: string, parameters: Record<string, string>): Promise<T> {
  return documentOf<T>(await requestDocument(route, parameters));
}

/** Every known repository as the data source lists it. */
export async function loadRepositories(): Promise<KnownRepository[]> {
  if (staticDocument !== undefined) return staticDocument.repositories;
  return fetchDocument<KnownRepository[]>("repositories", {});
}

/** A repository's graph document; rejects for a repository the source holds no graph of. */
export async function loadGraph(repository: string): Promise<MapGraph> {
  if (staticDocument === undefined) return fetchDocument<MapGraph>("graph", { repository });
  const graph = staticDocument.graphs[repository];
  if (graph === undefined) throw new Error(`This copy holds no repository named "${repository}".`);
  return graph;
}

interface RevisionedSummary {
  /** What the server names this summary by. */
  revision: string;
  summary: RepositorySummary;
}

/** The last summary the server sent per repository, so showing the start page again costs no unchanged body. */
const heldSummaries = new Map<string, RevisionedSummary>();

/** What the start page shows of a repository: the server's summary, in a static copy that of the embedded graph. */
export async function loadSummary(repository: string): Promise<RepositorySummary> {
  if (staticDocument !== undefined) return summarizeGraph(await loadGraph(repository));
  const held = heldSummaries.get(repository);
  const headers: Record<string, string> = held === undefined ? {} : { "if-none-match": held.revision };
  const response = await requestDocument("summary", { repository }, headers);
  if (response.status === 304) return held!.summary;
  const summary = await documentOf<RepositorySummary>(response);
  heldSummaries.set(repository, { revision: response.headers.get("etag")!, summary });
  return summary;
}

export interface PolledGraph {
  graph: MapGraph;
  /** What the server names this graph by; null in a static copy. */
  revision: string | null;
}

/** loadGraph for the reload loop: null when the server's graph still has `heldRevision`. */
export async function pollGraph(repository: string, heldRevision: string | null): Promise<PolledGraph | null> {
  if (staticDocument !== undefined) return { graph: await loadGraph(repository), revision: null };
  const headers: Record<string, string> = heldRevision === null ? {} : { "if-none-match": heldRevision };
  const response = await requestDocument("graph", { repository }, headers);
  if (response.status === 304) return null;
  return { graph: await documentOf<MapGraph>(response), revision: response.headers.get("etag") };
}
