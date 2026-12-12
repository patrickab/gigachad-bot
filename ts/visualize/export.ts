/**
 * The viewer's static copy: `exportViewer` of the contract repo-map-visualize writes the page, its assets and the document to a directory.
 *
 * - A fixed layout: index.html, client.js, styles.css, vendor/<name> per asset, graph.js; nothing else in the directory is touched
 * - File names come only from that layout and the assets' vendor names, never from input
 * - graph.js is one classic-script statement setting `window.REPO_MAP_GRAPH`, so the copy opens from file:// without fetch
 * - The document is read before anything is written: a failing read leaves the directory as it was
 * - Takes the assets as a value and the document from graph.ts; never imports the page, the client or the loader
 * - Adapted from OpenWiki (src/visualize/static-export.ts), MIT, licence text in ts/visualize/vendor/LICENSE.openwiki.txt
 */
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { StoreOptions } from "../index.ts";
import { readMapGraph } from "./graph.ts";
import type { MapGraph, ViewerAssets } from "./types.ts";

export interface ViewerExport {
  repositoryDir: string;
  /** Created when missing; the files below are overwritten, nothing else in it is touched. */
  outputDir: string;
  assets: ViewerAssets;
  storeOptions?: Partial<StoreOptions>;
}

const VENDOR_DIRECTORY = "vendor";

function graphScript(graph: MapGraph): string {
  return `window.REPO_MAP_GRAPH = ${JSON.stringify(graph)};\n`;
}

/** The copy's files: relative path to content. */
function exportFiles(assets: ViewerAssets, graph: MapGraph): Map<string, string> {
  const files = new Map<string, string>([
    ["index.html", assets.staticPage],
    ["client.js", assets.clientJs],
    ["styles.css", assets.stylesCss],
    ["graph.js", graphScript(graph)],
  ]);
  for (const [name, text] of Object.entries(assets.vendor)) files.set(join(VENDOR_DIRECTORY, name), text);
  return files;
}

/** Write the static copy of the repository's document of this moment to `outputDir`. */
export async function exportViewer(viewerExport: ViewerExport): Promise<void> {
  const { repositoryDir, outputDir, assets, storeOptions } = viewerExport;
  const graph = await readMapGraph(repositoryDir, storeOptions);

  await mkdir(join(outputDir, VENDOR_DIRECTORY), { recursive: true });
  for (const [relativePath, content] of exportFiles(assets, graph)) {
    await writeFile(join(outputDir, relativePath), content);
  }
}
