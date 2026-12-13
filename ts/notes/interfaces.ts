/**
 * The interface rows of a repository: the names each file offers to files of other directories, with their importers.
 *
 * - Provides `interfaceRows` and `WHOLE_MODULE_NAME` (contract repo-map-interfaces); ts/notes/read.ts calls it with the
 *   uses of every file it analysed, the renderers name the whole-module row by the constant
 * - Consumes `ImportUse` of ts/notes/imports.ts and `exportDefinitions` of ts/notes/exports.ts
 * - Pure: no I/O, no git; the texts come from the caller
 * - A use counts when the importer's own directory differs from the imported file's and the imported file has import analysis
 * - Definitions are looked up once per imported file, only for the asked files
 */
import { posix } from "node:path";
import { exportDefinitions } from "./exports.ts";
import { hasImportAnalysis, type ImportUse } from "./imports.ts";
import type { FileInterface } from "./types.ts";

/** The name of the row of kind "module": a use of the whole file. */
export const WHOLE_MODULE_NAME = "whole module";

/** The importers of one imported file, by exported name, and of the whole file. */
interface ImportersOfFile {
  byName: Map<string, Set<string>>;
  ofWholeModule: Set<string>;
}

/**
 * The rows of the imported files, sorted by path then name.
 *
 * - `usesByImporter`: each analysed file of the tree -> its `importUses`
 * - `textOf`: an imported file's text; null when it has no content, which makes its names unknown
 * - `askedPaths`: only rows of these files are answered and only their texts read; omitted = every file
 */
export function interfaceRows(
  usesByImporter: ReadonlyMap<string, readonly ImportUse[]>,
  textOf: (path: string) => string | null,
  askedPaths?: ReadonlySet<string>,
): FileInterface[] {
  const importersByFile = countedImporters(usesByImporter, askedPaths);
  const sortedPaths = [...importersByFile.keys()].sort();
  return sortedPaths.flatMap((path) => rowsOfFile(path, importersByFile.get(path)!, textOf(path)));
}

/** The importers of each asked imported file that count: from another directory, onto a file with import analysis. */
function countedImporters(
  usesByImporter: ReadonlyMap<string, readonly ImportUse[]>,
  askedPaths: ReadonlySet<string> | undefined,
): Map<string, ImportersOfFile> {
  const importersByFile = new Map<string, ImportersOfFile>();
  for (const [importer, uses] of usesByImporter) {
    for (const use of uses) {
      const isAsked = askedPaths === undefined || askedPaths.has(use.path);
      const isAcrossDirectories = posix.dirname(importer) !== posix.dirname(use.path);
      if (!isAsked || !isAcrossDirectories || !hasImportAnalysis(use.path)) continue;

      const importers = importersByFile.get(use.path) ?? { byName: new Map(), ofWholeModule: new Set() };
      for (const name of use.names) importers.byName.set(name, (importers.byName.get(name) ?? new Set()).add(importer));
      if (use.wholeModule) importers.ofWholeModule.add(importer);
      importersByFile.set(use.path, importers);
    }
  }
  return importersByFile;
}

/** The rows of one file, sorted by name. */
function rowsOfFile(path: string, importers: ImportersOfFile, text: string | null): FileInterface[] {
  const names = new Set(importers.byName.keys());
  const definitions = exportDefinitions(path, text ?? "", names);
  const nameRows = [...names].map((name): FileInterface => {
    const definition = definitions.get(name)!;
    return { path, name, ...definition, importedBy: sorted(importers.byName.get(name)!) };
  });
  if (importers.ofWholeModule.size > 0) {
    const importedBy = sorted(importers.ofWholeModule);
    nameRows.push({ path, name: WHOLE_MODULE_NAME, kind: "module", line: null, description: "", signature: "", importedBy });
  }
  return nameRows.sort((first, second) => compareCodeUnits(first.name, second.name));
}

function sorted(paths: ReadonlySet<string>): string[] {
  return [...paths].sort();
}

function compareCodeUnits(first: string, second: string): number {
  if (first === second) return 0;
  return first < second ? -1 : 1;
}
