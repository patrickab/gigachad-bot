/**
 * The one home of "static copy or served": the static copy's document, or GET requests to the server's API.
 *
 * - Static copy: `window.REPO_MAP_STATIC`, set by the sibling graph.js before the client runs; such a page never fetches
 * - Served page: every request is relative to the page (`./api/<route>`), parameters through encodeURIComponent, so the
 *   page works behind a proxy that mounts it under a path prefix
 * - Reads the document through `globalThis`, so this module also loads outside a browser (tests of app.ts)
 */
import type { KnownRepository } from "../../index.ts";
import type { MapGraph, StaticDocument } from "../types.ts";

/** The static copy's document; undefined on the served page. */
export const staticDocument: StaticDocument | undefined = (globalThis as { REPO_MAP_STATIC?: StaticDocument }).REPO_MAP_STATIC;

/** GET `./api/<route>?<parameters>` as JSON; rejects with the response's text (or its status line) for a non-2xx answer. Served page only. */
export async function fetchDocument<T>(route: string, parameters: Record<string, string>): Promise<T> {
  const query = Object.entries(parameters)
    .map(([name, value]) => `${encodeURIComponent(name)}=${encodeURIComponent(value)}`)
    .join("&");
  const url = `./api/${route}${query === "" ? "" : `?${query}`}`;
  const response = await fetch(url);
  const text = await response.text();
  if (!response.ok) throw new Error(text === "" ? `${response.status} ${response.statusText}` : text);
  return JSON.parse(text) as T;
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
