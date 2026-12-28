/** Where the page's data comes from: the document embedded in a static copy, which never fetches, or the viewer's server. */
import type { KnownRepository } from "../../index.ts";
import { type RepositorySummary, summarizeGraph } from "../client-lib.ts";
import type { MapGraph, StaticDocument } from "../types.ts";

// Through `globalThis`, not `window`, so that tests can load this module outside a browser
/** Undefined on the served page. */
export const staticDocument: StaticDocument | undefined = (globalThis as { REPO_MAP_STATIC?: StaticDocument }).REPO_MAP_STATIC;

function requestDocument(route: string, parameters: Record<string, string>, headers?: Record<string, string>): Promise<Response> {
  const query = Object.entries(parameters)
    .map(([name, value]) => `${encodeURIComponent(name)}=${encodeURIComponent(value)}`)
    .join("&");
  // Relative, so the page works behind a proxy that mounts it under a path prefix
  const url = `./api/${route}${query === "" ? "" : `?${query}`}`;
  return fetch(url, { headers });
}

/** Rejects with the answer's text, or its status line, when it is not 2xx. */
async function documentOf<T>(response: Response): Promise<T> {
  const text = await response.text();
  if (!response.ok) throw new Error(text === "" ? `${response.status} ${response.statusText}` : text);
  return JSON.parse(text) as T;
}

/** Served page only; rejects for an answer that is not 2xx. */
export async function fetchDocument<T>(route: string, parameters: Record<string, string>): Promise<T> {
  return documentOf<T>(await requestDocument(route, parameters));
}

export async function loadRepositories(): Promise<KnownRepository[]> {
  if (staticDocument !== undefined) return staticDocument.repositories;
  return fetchDocument<KnownRepository[]>("repositories", {});
}

/** Rejects for a repository the source holds no graph of. */
export async function loadGraph(repository: string): Promise<MapGraph> {
  if (staticDocument === undefined) return fetchDocument<MapGraph>("graph", { repository });
  const graph = staticDocument.graphs[repository];
  if (graph === undefined) throw new Error(`This copy holds no repository named "${repository}".`);
  return graph;
}

interface RevisionedSummary {
  revision: string;
  summary: RepositorySummary;
}

/** The last answer per repository, so that the server sends no unchanged summary again. */
const heldSummaries = new Map<string, RevisionedSummary>();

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
  /** Null in a static copy. */
  revision: string | null;
}

/** Null when the server's graph still has `heldRevision`. */
export async function pollGraph(repository: string, heldRevision: string | null): Promise<PolledGraph | null> {
  if (staticDocument !== undefined) return { graph: await loadGraph(repository), revision: null };
  const headers: Record<string, string> = heldRevision === null ? {} : { "if-none-match": heldRevision };
  const response = await requestDocument("graph", { repository }, headers);
  if (response.status === 304) return null;
  return { graph: await documentOf<MapGraph>(response), revision: response.headers.get("etag") };
}
