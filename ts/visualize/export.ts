/**
 * The viewer's static copy: `exportViewer` of the contract repo-map-viewer writes the page, its assets and the documents to a directory.
 *
 * - A fixed layout: index.html, client.js, styles.css, vendor/<name> per asset, graph.js; nothing else in the directory is touched
 * - File names come only from that layout and the assets' vendor names, never from a repository's name
 * - graph.js is one classic-script statement setting `window.REPO_MAP_STATIC` to a StaticDocument, so the copy opens
 *   from file:// without fetch
 * - Without a repository: the whole listing and a graph per available repository; with a name: that entry and its graph
 * - Every document is read before anything is written: a failing read or an unknown name leaves the directory as it was
 * - Takes the assets as a value and the documents from graph.ts; never imports the page, the client or the loader
 * - Adapted from OpenWiki (src/visualize/static-export.ts), MIT, licence text in ts/visualize/vendor/LICENSE.openwiki.txt
 */
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { listRepositories, type KnownRepository } from "../index.ts";
import { findAvailableRepository, readKnownRepositoryGraph } from "./graph.ts";
import type { StaticDocument, ViewerAssets } from "./types.ts";

export interface ViewerExport {
  /** The one repository to export, by name; null: the start page and every available repository. */
  repository: string | null;
  /** Created when missing; the files of the layout are overwritten, nothing else in it is touched. */
  outputDir: string;
  assets: ViewerAssets;
  /** The memory-store root; default memory-store's. */
  root?: string;
}

const VENDOR_DIRECTORY = "vendor";

function staticScript(document: StaticDocument): string {
  return `window.REPO_MAP_STATIC = ${JSON.stringify(document)};\n`;
}

/** The copy's files: relative path to content. */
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

/** The exported repositories' listing and graphs of this moment. */
async function readStaticDocument(repository: string | null, root: string | undefined): Promise<StaticDocument> {
  const knownRepositories = await listRepositories({ root });
  const exportedRepositories: KnownRepository[] =
    repository === null ? knownRepositories : [findAvailableRepository(knownRepositories, repository)];
  const availableRepositories = exportedRepositories.filter((known) => known.isAvailable);
  const graphs = await Promise.all(availableRepositories.map((known) => readKnownRepositoryGraph(known, root)));
  const graphsByName = Object.fromEntries(availableRepositories.map((known, index) => [known.name, graphs[index]!]));
  return { repositories: exportedRepositories, graphs: graphsByName, openRepository: repository };
}

/** Write the static copy of the repositories' documents of this moment to `outputDir`. */
export async function exportViewer(viewerExport: ViewerExport): Promise<void> {
  const { repository, outputDir, assets, root } = viewerExport;
  const document = await readStaticDocument(repository, root);

  await mkdir(join(outputDir, VENDOR_DIRECTORY), { recursive: true });
  for (const [relativePath, content] of exportFiles(assets, document)) {
    await writeFile(join(outputDir, relativePath), content);
  }
}
