/**
 * Writes a repository's map as markdown pages into an output directory, where only `module-map.md` and `map/` are
 * written or removed. A failed render is completed by running it again.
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

/** Paths are relative to `outDir`, POSIX, sorted. */
export interface RenderResult extends SyncResult {
  /** Absolute. */
  outDir: string;
  parseErrorFileCount: number;
  /** Files of the map whose text parsed with errors or not at all. */
  parseErrorFiles: string[];
}

/** Touches only the files that change. */
export async function renderMap(repositoryDir: string, options: RenderOptions = {}): Promise<RenderResult> {
  const { out = DEFAULT_OUT_DIRECTORY, ...readOptions } = options;
  const outDir = resolve(repositoryDir, out);
  const snapshot = await readRepository(repositoryDir, readOptions);
  const syncResult = await syncPages(outDir, renderedPagesOf(snapshot), { owned: OWNED_OUTPUT_PATHS });
  const parseErrorFiles = [...snapshot.diagnostics.parseErrorFiles].sort();
  return { outDir, ...syncResult, parseErrorFileCount: parseErrorFiles.length, parseErrorFiles };
}
