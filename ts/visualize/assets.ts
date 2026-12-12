/**
 * The viewer's assets: `loadViewerAssets` of the contract repo-map-visualize, the only code reading the package's own viewer files.
 *
 * - The client is bundled from client.ts by Bun's own bundler (target browser, format iife) in memory: one classic
 *   script that also loads from file://; nothing is written to disk, no build step
 * - styles.css and every file of vendor/ are read from beside this module, so it works wherever the package is installed
 * - Read once per call; server.ts and export.ts take the result as a value
 */
import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import { PAGE, STATIC_PAGE } from "./page.ts";
import type { ViewerAssets } from "./types.ts";

const CLIENT_ENTRY = join(import.meta.dir, "client.ts");
const STYLES_PATH = join(import.meta.dir, "styles.css");
const VENDOR_DIRECTORY = join(import.meta.dir, "vendor");

/** client.ts and what it imports as one classic script. */
async function bundleClient(): Promise<string> {
  const build = await Bun.build({ entrypoints: [CLIENT_ENTRY], target: "browser", format: "iife" });
  const [bundle] = build.outputs;
  if (!build.success || build.outputs.length !== 1 || bundle === undefined) {
    const messages = build.logs.map((log) => log.message).join("; ");
    throw new Error(`the viewer's client did not bundle into one script: ${messages}`);
  }
  return bundle.text();
}

/** Every file of vendor/ by file name. */
async function readVendorFiles(): Promise<Record<string, string>> {
  const fileNames = (await readdir(VENDOR_DIRECTORY)).sort();
  const contents = await Promise.all(fileNames.map((fileName) => readFile(join(VENDOR_DIRECTORY, fileName), "utf8")));
  return Object.fromEntries(fileNames.map((fileName, index) => [fileName, contents[index]!]));
}

export async function loadViewerAssets(): Promise<ViewerAssets> {
  const [clientJs, stylesCss, vendor] = await Promise.all([bundleClient(), readFile(STYLES_PATH, "utf8"), readVendorFiles()]);
  return { page: PAGE, staticPage: STATIC_PAGE, clientJs, stylesCss, vendor };
}
