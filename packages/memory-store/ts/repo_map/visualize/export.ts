/**
 * Writes the viewer's static copy: the page with the maps of one or all repositories embedded, which opens from disk.
 * Adapted from OpenWiki's src/visualize/static-export.ts (MIT; licence text in vendor/LICENSE.openwiki.txt).
 */
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { listRepositories, type KnownRepository } from "../index.ts";
import { findAvailableRepository, readKnownRepositoryDocuments, type RepositoryDocuments } from "./graph.ts";
import type { StaticDocument, ViewerAssets } from "./types.ts";

export interface ViewerExport {
  /** Null exports every available repository, and the page opens on the list. */
  repository: string | null;
  /** Created when missing; files of the copy are overwritten, others stay. */
  outputDir: string;
  assets: ViewerAssets;
  /** The memory-store root; default memory-store's. */
  root?: string;
}

const VENDOR_DIRECTORY = "vendor";

function staticScript(document: StaticDocument): string {
  return `window.REPO_MAP_STATIC = ${JSON.stringify(document)};\n`;
}

/** Contents by relative path. */
function exportFiles(assets: ViewerAssets, document: StaticDocument): Map<string, string> {
  const files = new Map<string, string>([
    ["index.html", assets.staticPage],
    ["client.js", assets.clientJs],
    ["styles.css", assets.stylesCss],
    ["graph.js", staticScript(document)],
  ]);
  for (const [name, text] of Object.entries(assets.vendor)) files.set(join(VENDOR_DIRECTORY, name), text);
  return files;
}

async function readStaticDocument(repository: string | null, root: string | undefined): Promise<StaticDocument> {
  const knownRepositories = await listRepositories({ root });
  const exportedRepositories: KnownRepository[] =
    repository === null ? knownRepositories : [findAvailableRepository(knownRepositories, repository)];
  const availableRepositories = exportedRepositories.filter((known) => known.isAvailable);
  const documents = await Promise.all(availableRepositories.map((known) => readKnownRepositoryDocuments(known, root)));
  const byName = <Value>(pick: (repositoryDocuments: RepositoryDocuments) => Value): Record<string, Value> =>
    Object.fromEntries(documents.map((repositoryDocuments) => [repositoryDocuments.graph.repository, pick(repositoryDocuments)]));
  return {
    repositories: exportedRepositories,
    graphs: byName((repositoryDocuments) => repositoryDocuments.graph),
    openRepository: repository,
    pages: byName((repositoryDocuments) => repositoryDocuments.pages),
    searchIndexes: byName((repositoryDocuments) => repositoryDocuments.searchIndex),
  };
}

/** An unknown repository or a failing read rejects before anything is written. */
export async function exportViewer(viewerExport: ViewerExport): Promise<void> {
  const { repository, outputDir, assets, root } = viewerExport;
  const document = await readStaticDocument(repository, root);

  await mkdir(join(outputDir, VENDOR_DIRECTORY), { recursive: true });
  for (const [relativePath, content] of exportFiles(assets, document)) {
    await writeFile(join(outputDir, relativePath), content);
  }
}
