/** Guards the plugin boundary: plugin source reaches the core only through `plugin-kit.ts`. */
import { expect, test } from "bun:test";
import { readdir, readFile } from "node:fs/promises";
import { dirname, join, relative, resolve, sep } from "node:path";

const CORE_ROOT = import.meta.dir;
const PLUGIN_KIT = join(CORE_ROOT, "plugin-kit.ts");
const PLUGIN_FOLDERS = ["user_memory", "repo_map", "changelog", "exploration"].map((name) => join(CORE_ROOT, name));
const RELATIVE_SPECIFIER = /(?:\bfrom\s*|\bimport\s*\(?\s*)["'](\.{1,2}\/[^"']+)["']/g;

function isPluginSource(path: string): boolean {
  return /\.tsx?$/.test(path) && !/\.test\.tsx?$/.test(path) && !path.endsWith(".d.ts");
}

async function pluginSources(folder: string): Promise<string[]> {
  const entries = await readdir(folder, { recursive: true, withFileTypes: true });
  return entries
    .filter((entry) => entry.isFile())
    .map((entry) => join(entry.parentPath, entry.name))
    .filter(isPluginSource);
}

function isInside(folder: string, path: string): boolean {
  return path.startsWith(folder + sep);
}

test("plugin sources leave their plugin folder only through plugin-kit.ts", async () => {
  const bypassingImports: string[] = [];
  for (const folder of PLUGIN_FOLDERS) {
    for (const source of await pluginSources(folder)) {
      const code = await readFile(source, "utf8");
      for (const [, specifier] of code.matchAll(RELATIVE_SPECIFIER)) {
        const target = resolve(dirname(source), specifier);
        if (isInside(folder, target) || target === PLUGIN_KIT) continue;
        bypassingImports.push(`${relative(CORE_ROOT, source)} -> ${specifier}`);
      }
    }
  }
  expect(bypassingImports).toEqual([]);
});
