/**
 * The interface rows of a repository: the names each file offers to files of other directories, with their importers.
 *
 * - Provides `interfaceRows` (contract repo-map-interfaces); ts/notes/read.ts calls it with the uses, name uses and
 *   re-exports of every file it analysed
 * - Consumes `ImportUse`, `NameUse` and `ReExport` of ts/notes/imports.ts and `exportDefinitionLookup` of ts/notes/exports.ts
 * - Pure: no I/O, no git; the texts come from the caller
 * - Re-exports are followed to the defining file, through any number of hops, a cycle ending the search unresolved
 *   - An importer of a name counts for the file it imports from and for the defining file, each judged against its own directory
 *   - The imported file's row becomes kind "re-export" naming the defining file; an unresolved name keeps today's row
 * - A use of a whole file (namespace, side effect, `export * as ns`, Python `import m`) gives no row; it stays an edge only
 * - A row's use count per importer is how often the importer uses the name it imports it by (`NameUse`), also through re-exports
 * - A use counts when the importer's own directory differs from the credited file's and the credited file has import analysis
 * - Each file's text is parsed at most once, also files that only hand names on
 */
import { posix } from "node:path";
import { type ExportDefinition, exportDefinitionLookup } from "./exports.ts";
import { hasImportAnalysis, type ImportUse, type NameUse, type ReExport } from "./imports.ts";
import type { FileInterface } from "./types.ts";

/** The importers of one credited file by exported name, each with its use count; the names it hands on, by name. */
interface ImportersOfFile {
  byName: Map<string, Map<string, number>>;
  handedOn: Map<string, ReExportHop>;
}

/** Where a name is defined: a name of `path`, or its whole module (name null). */
interface Definition {
  path: string;
  name: string | null;
}

/** A name a file hands on: the line of the statement doing so and the definition it ends at. */
interface ReExportHop {
  line: number;
  definition: Definition;
}

/** What the rows are computed from: the texts of the tree's files, the re-exports and the name uses of each. */
interface TreeTexts {
  textOf: (path: string) => string | null;
  reExportsOf: (path: string) => readonly ReExport[];
  nameUsesOf: (path: string) => readonly NameUse[];
}

/**
 * The rows of the imported files, sorted by path then name.
 *
 * - `usesByImporter`: each analysed file of the tree -> its `importUses`
 * - `textOf`: an analysed file's text; null when it has no content, which makes its names unknown
 * - `reExportsOf`: an analysed file's `reExports`
 * - `nameUsesOf`: an analysed file's `nameUses`; a name it lacks counts 0 uses
 * - `askedPaths`: only rows of these files are answered; omitted = every file
 */
export function interfaceRows(
  usesByImporter: ReadonlyMap<string, readonly ImportUse[]>,
  texts: TreeTexts,
  askedPaths?: ReadonlySet<string>,
): FileInterface[] {
  const definitionOf = definitionLookup(texts.textOf);
  const followReExport = reExportFollower(definitionOf, texts.reExportsOf);
  const importersByFile = countedImporters(usesByImporter, texts.nameUsesOf, followReExport, askedPaths);
  const sortedPaths = [...importersByFile.keys()].sort();
  return sortedPaths.flatMap((path) => rowsOfFile(path, importersByFile.get(path)!, definitionOf));
}

/** The definition of a name of a file; each file parsed once, each name looked up once. */
function definitionLookup(textOf: TreeTexts["textOf"]): (path: string, name: string) => ExportDefinition {
  const lookupByPath = new Map<string, (name: string) => ExportDefinition>();
  const definitions = new Map<string, ExportDefinition>();
  return (path, name) => {
    const key = `${path}\n${name}`;
    const known = definitions.get(key);
    if (known) return known;
    if (!lookupByPath.has(path)) lookupByPath.set(path, exportDefinitionLookup(path, textOf(path) ?? ""));
    const definition = lookupByPath.get(path)!(name);
    definitions.set(key, definition);
    return definition;
  };
}

/**
 * Where a name of a file that the file hands on is defined, with the statement handing it on; null when the file
 * defines it itself or the definition cannot be found. Answers are memoised.
 *
 * - An explicit re-export of the name wins over star re-exports, which are tried only without one, in statement order
 */
function reExportFollower(
  definitionOf: (path: string, name: string) => ExportDefinition,
  reExportsOf: TreeTexts["reExportsOf"],
): (path: string, name: string) => ReExportHop | null {
  const hops = new Map<string, ReExportHop | null>();

  function definitionReached(path: string, name: string, visited: Set<string>): Definition | null {
    const { kind } = definitionOf(path, name);
    const isDefinedHere = kind !== "re-export" && kind !== "unknown";
    if (isDefinedHere) return { path, name };
    return hopOf(path, name, visited)?.definition ?? null;
  }

  function hopOf(path: string, name: string, visited: Set<string>): ReExportHop | null {
    const key = `${path}\n${name}`;
    if (hops.has(key)) return hops.get(key)!;
    if (visited.has(key)) return null;
    visited.add(key);
    const reExports = reExportsOf(path);
    const explicit = reExports.filter((reExport) => reExport.exportedName === name);
    const candidates = explicit.length > 0 ? explicit : reExports.filter((reExport) => reExport.exportedName === null);
    let hop: ReExportHop | null = null;
    for (const reExport of candidates) {
      const takenName = reExport.exportedName === null ? name : reExport.name;
      const definition = takenName === null ? { path: reExport.path, name: null } : definitionReached(reExport.path, takenName, visited);
      if (definition) {
        hop = { line: reExport.line, definition };
        break;
      }
    }
    // Only a final answer is memoised: one cut short by a cycle depends on where the search started.
    if (hop !== null) hops.set(key, hop);
    return hop;
  }

  return (path, name) => {
    const { kind } = definitionOf(path, name);
    const isHandedOn = kind === "re-export" || kind === "unknown";
    return isHandedOn ? hopOf(path, name, new Set()) : null;
  };
}

/**
 * The importers of each asked file that count: from another directory, onto a file with import analysis.
 *
 * - A name handed on counts for the imported file and for the defining file; a whole-module use counts for none
 */
function countedImporters(
  usesByImporter: ReadonlyMap<string, readonly ImportUse[]>,
  nameUsesOf: TreeTexts["nameUsesOf"],
  followReExport: (path: string, name: string) => ReExportHop | null,
  askedPaths: ReadonlySet<string> | undefined,
): Map<string, ImportersOfFile> {
  const importersByFile = new Map<string, ImportersOfFile>();
  const importersOf = (path: string, importer: string): ImportersOfFile | null => {
    const isAsked = askedPaths === undefined || askedPaths.has(path);
    const isAcrossDirectories = posix.dirname(importer) !== posix.dirname(path);
    if (!isAsked || !isAcrossDirectories || !hasImportAnalysis(path)) return null;
    if (!importersByFile.has(path)) importersByFile.set(path, { byName: new Map(), handedOn: new Map() });
    return importersByFile.get(path)!;
  };
  const credit = (definition: Definition, importer: string, useCount: number): void => {
    if (definition.name === null) return;
    const importers = importersOf(definition.path, importer);
    if (importers === null) return;
    const useCountByImporter = importers.byName.get(definition.name) ?? new Map<string, number>();
    useCountByImporter.set(importer, (useCountByImporter.get(importer) ?? 0) + useCount);
    importers.byName.set(definition.name, useCountByImporter);
  };

  for (const [importer, uses] of usesByImporter) {
    const useCountOf = useCountLookup(nameUsesOf(importer));
    // A binding's uses are added once: an importer reaching a definition by two bindings uses it through both.
    const creditedBindings = new Set<string>();
    for (const use of uses) {
      if (!hasImportAnalysis(use.path)) continue;
      for (const name of use.names) {
        const binding = `${use.path}\n${name}`;
        if (creditedBindings.has(binding)) continue;
        creditedBindings.add(binding);
        const useCount = useCountOf(use.path, name);
        credit({ path: use.path, name }, importer, useCount);
        const hop = followReExport(use.path, name);
        if (hop === null) continue;
        importersOf(use.path, importer)?.handedOn.set(name, hop);
        credit(hop.definition, importer, useCount);
      }
    }
  }
  return importersByFile;
}

/** How often the importer uses a name of a file; several bindings of one name add up. */
function useCountLookup(nameUses: readonly NameUse[]): (path: string, name: string) => number {
  const useCounts = new Map<string, number>();
  for (const { path, name, useCount } of nameUses) {
    const key = `${path}\n${name}`;
    useCounts.set(key, (useCounts.get(key) ?? 0) + useCount);
  }
  return (path, name) => useCounts.get(`${path}\n${name}`) ?? 0;
}

/** The rows of one file, sorted by name; a name handed on is a re-export row naming its defining file. */
function rowsOfFile(
  path: string,
  importers: ImportersOfFile,
  definitionOf: (path: string, name: string) => ExportDefinition,
): FileInterface[] {
  const nameRows = [...importers.byName].map(([name, useCountByImporter]): FileInterface => {
    const importedBy = [...useCountByImporter.keys()].sort();
    const useCounts = { useCount: sum(useCountByImporter.values()), useCountByImporter: Object.fromEntries(useCountByImporter) };
    const hop = importers.handedOn.get(name);
    if (hop === undefined) return { path, name, ...definitionOf(path, name), importedBy, ...useCounts };
    const definedIn = hop.definition.path;
    const definedAs = hop.definition.name === null ? {} : { definedAs: hop.definition.name };
    const handedOn = { kind: "re-export", line: hop.line, description: `from ${definedIn}`, documentation: "", signature: "" } as const;
    return { path, name, ...handedOn, definedIn, ...definedAs, importedBy, ...useCounts };
  });
  return nameRows.sort((first, second) => compareCodeUnits(first.name, second.name));
}

function sum(values: Iterable<number>): number {
  let total = 0;
  for (const value of values) total += value;
  return total;
}

function compareCodeUnits(first: string, second: string): number {
  if (first === second) return 0;
  return first < second ? -1 : 1;
}
