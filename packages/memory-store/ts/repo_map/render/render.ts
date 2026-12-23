/**
 * Render a repository's map as markdown files into an output directory: `renderMap` of the contract repo-map-render.
 *
 * - Composes the snapshot read (`readRepository` of ts/notes/snapshot.ts, `commit` passed on), the pure pages
 *   (ts/render/pages.ts) and memory-store's `syncPages`, the only code that writes
 * - The sync owns `module-map.md` and `map/` only: other files of the output directory are never written or removed;
 *   `module-map.md` is a page of every render, so it is never removed
 * - `out` is resolved against `repositoryDir`; default `.docs` in it
 * - Calls no model and performs no git action; nothing is caught, so a failure rejects and a rerun converges
 */
import { resolve } from "node:path";
import { type SyncResult, syncPages } from "../../plugin-kit.ts";
import { readRepository } from "../notes/snapshot.ts";
import type { StoreOptions } from "../types.ts";
import { renderedPagesOf } from "./pages.ts";

const DEFAULT_OUT_DIRECTORY = ".docs";
const OWNED_OUTPUT_PATHS = ["module-map.md", "map/"];

export interface RenderOptions extends Partial<StoreOptions> {
  /** Output directory, absolute or relative to `repositoryDir`; default `.docs` in `repositoryDir`. */
  out?: string;
  /** The tree rendered; omitted = the working tree of `repositoryDir`. */
  commit?: string;
}

/** What the output directory holds, wrote and removed; paths relative to `outDir`, POSIX, sorted. */
export interface RenderResult extends SyncResult {
  /** Absolute. */
  outDir: string;
  /** Files of the map whose text parsed with errors or not at all: `diagnostics.parseErrorFiles.length` of the snapshot. */
  parseErrorFileCount: number;
  /** The same files by path, sorted. */
  parseErrorFiles: string[];
}

/** Write the map of the repository at `repositoryDir` into the output directory, touching only the files that change. */
export async function renderMap(repositoryDir: string, options: RenderOptions = {}): Promise<RenderResult> {
  const { out = DEFAULT_OUT_DIRECTORY, ...readOptions } = options;
  const outDir = resolve(repositoryDir, out);
  const snapshot = await readRepository(repositoryDir, readOptions);
  const syncResult = await syncPages(outDir, renderedPagesOf(snapshot), { owned: OWNED_OUTPUT_PATHS });
  const parseErrorFiles = [...snapshot.diagnostics.parseErrorFiles].sort();
  return { outDir, ...syncResult, parseErrorFileCount: parseErrorFiles.length, parseErrorFiles };
}
