/**
 * The interface rows of a repository: every name each file offers, with the files importing it.
 *
 * - Provides `interfaceRows` (contract repo-map-interfaces); ts/notes/read.ts calls it with the analysis of every
 *   file it analysed
 * - Consumes the FileAnalysis of ts/analysis (contract repo-map-source-analysis): imports, definitions, re-exports, name uses, member uses
 * - Pure: no I/O, no git, no parse; the analyses come from the caller
 * - A file's rows: every definition of its analysis with `exported` true, plus every name another file imports from it
 *   (Python import bindings not in `__all__` are not `exported`, so they are rows only when imported from there)
 * - A row's `importedBy` may be empty: an exported name nobody imports, use count 0
 * - A name's definition is the analysis's definition of that name, whatever its `exported` says; a name the analysis
 *   lacks, or a file without analysis, is kind "unknown" without a line
 * - A row's description is `paragraphLine` (ts/module-map/module-lines.ts) of its documentation
 * - Re-exports are followed to the defining file, through any number of hops, a cycle ending the search unresolved
 *   - An importer of a name counts for the file it imports from and for the defining file
 *   - The handing-on file's row is kind "re-export" naming the defining file, imported or not; an unresolved name
 *     keeps its own definition's row
 * - A use of a whole file (namespace, side effect, `export * as ns`, Python `import m`) gives no row; it stays an edge only
 * - A row's use count per importer is how often the importer uses the name it imports it by (`NameUse`), also through re-exports
 * - Importers count from every directory, the file's own included; a file is never its own importer. Only files whose
 *   language has import resolution (`languageOf` of ts/analysis) have rows
 * - Names are taken from import statements resolving to exactly one file; a package directory gives no names
 * - A member reached through a package binding (`memberUses`: Rust's `module::Name`) is credited to the first resolved file,
 *   in path order, with an exported definition of it, counted like a named import; a member no resolved file exports
 *   gives no row
 */
import { languageOf, type FileAnalysis, type NameUse } from "../analysis/index.ts";
import { paragraphLine } from "../module-map/module-lines.ts";
import type { FileInterface } from "./types.ts";

/** What a row says about a name's definition. */
type DefinitionFacts = Pick<FileInterface, "kind" | "line" | "endLine" | "description" | "documentation" | "signature">;

const UNKNOWN_DEFINITION: DefinitionFacts = { kind: "unknown", line: null, endLine: null, description: "", documentation: "", signature: "" };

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

/**
 * The rows of every file, sorted by path then name.
 *
 * - `analyses`: each analysed file of the tree with content -> its analysis; a file absent has no imports and no names
 * - `askedPaths`: only rows of these files are answered; omitted = every file
 */
export function interfaceRows(analyses: ReadonlyMap<string, FileAnalysis>, askedPaths?: ReadonlySet<string>): FileInterface[] {
  const definitionOf = definitionLookup(analyses);
  const followReExport = reExportFollower(definitionOf, analyses);
  const importersByFile = offeredNames(analyses, followReExport, askedPaths);
  const sortedPaths = [...importersByFile.keys()].sort();
  return sortedPaths.flatMap((path) => rowsOfFile(path, importersByFile.get(path)!, definitionOf));
}

/** The definition of a name of a file, from its analysis; each file's definitions indexed once. */
function definitionLookup(analyses: ReadonlyMap<string, FileAnalysis>): (path: string, name: string) => DefinitionFacts {
  const factsByPath = new Map<string, Map<string, DefinitionFacts>>();
  const factsOfFile = (path: string): Map<string, DefinitionFacts> => {
    const definitions = analyses.get(path)?.definitions ?? [];
    const facts = definitions.map(({ name, kind, startLine, endLine, documentation, signature }) => {
      const description = paragraphLine(documentation);
      return [name, { kind, line: startLine, endLine, description, documentation, signature }] as const;
    });
    return new Map(facts);
  };
  return (path, name) => {
    if (!factsByPath.has(path)) factsByPath.set(path, factsOfFile(path));
    return factsByPath.get(path)!.get(name) ?? UNKNOWN_DEFINITION;
  };
}

/**
 * Where a name of a file that the file hands on is defined, with the statement handing it on; null when the file
 * defines it itself or the definition cannot be found. Answers are memoised.
 *
 * - An explicit re-export of the name wins over star re-exports, which are tried only without one, in statement order
 */
function reExportFollower(
  definitionOf: (path: string, name: string) => DefinitionFacts,
  analyses: ReadonlyMap<string, FileAnalysis>,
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
    const reExports = analyses.get(path)?.reExports ?? [];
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
 * The names each asked file with import resolution offers, each with its importers: its exported definitions, and
 * every name another file imports from it.
 *
 * - A name handed on counts for the imported file and for the defining file; a whole-module use counts for none
 */
function offeredNames(
  analyses: ReadonlyMap<string, FileAnalysis>,
  followReExport: (path: string, name: string) => ReExportHop | null,
  askedPaths: ReadonlySet<string> | undefined,
): Map<string, ImportersOfFile> {
  const importersByFile = new Map<string, ImportersOfFile>();
  const namesOf = (path: string): ImportersOfFile | null => {
    const isAsked = askedPaths === undefined || askedPaths.has(path);
    if (!isAsked || !hasImportResolution(path)) return null;
    if (!importersByFile.has(path)) importersByFile.set(path, { byName: new Map(), handedOn: new Map() });
    return importersByFile.get(path)!;
  };
  const importersOf = (path: string, importer: string): ImportersOfFile | null => (path === importer ? null : namesOf(path));
  const credit = (definition: Definition, importer: string, useCount: number): void => {
    if (definition.name === null) return;
    const importers = importersOf(definition.path, importer);
    if (importers === null) return;
    const useCountByImporter = importers.byName.get(definition.name) ?? new Map<string, number>();
    useCountByImporter.set(importer, (useCountByImporter.get(importer) ?? 0) + useCount);
    importers.byName.set(definition.name, useCountByImporter);
  };

  for (const [path, analysis] of analyses) addExportedNames(path, analysis, namesOf, followReExport);
  for (const [importer, analysis] of analyses) {
    const useCountOf = useCountLookup(analysis.nameUses);
    // A binding's uses are added once: an importer reaching a definition by two bindings uses it through both.
    const creditedBindings = new Set<string>();
    for (const record of analysis.imports) {
      for (const [member, useCount] of Object.entries(record.memberUses ?? {})) {
        const definingPath = record.resolved.find((path) => isExportedBy(analyses.get(path), member));
        if (definingPath !== undefined && hasImportResolution(definingPath)) credit({ path: definingPath, name: member }, importer, useCount);
      }
      if (record.resolved.length !== 1) continue;
      const imported = record.resolved[0]!;
      if (!hasImportResolution(imported)) continue;
      for (const { name } of record.names) {
        const binding = `${imported}\n${name}`;
        if (creditedBindings.has(binding)) continue;
        creditedBindings.add(binding);
        const useCount = useCountOf(imported, name);
        credit({ path: imported, name }, importer, useCount);
        const hop = followReExport(imported, name);
        if (hop === null) continue;
        importersOf(imported, importer)?.handedOn.set(name, hop);
        credit(hop.definition, importer, useCount);
      }
    }
  }
  return importersByFile;
}

/** Gives each exported definition of the file a row, without importers yet; a name handed on keeps its hop. */
function addExportedNames(
  path: string,
  analysis: FileAnalysis,
  namesOf: (path: string) => ImportersOfFile | null,
  followReExport: (path: string, name: string) => ReExportHop | null,
): void {
  const exportedNames = analysis.definitions.filter((definition) => definition.exported).map((definition) => definition.name);
  const names = exportedNames.length > 0 ? namesOf(path) : null;
  if (names === null) return;
  for (const name of exportedNames) {
    if (!names.byName.has(name)) names.byName.set(name, new Map());
    const hop = followReExport(path, name);
    if (hop !== null) names.handedOn.set(name, hop);
  }
}

function isExportedBy(analysis: FileAnalysis | undefined, name: string): boolean {
  return analysis?.definitions.some((definition) => definition.name === name && definition.exported) ?? false;
}

function hasImportResolution(path: string): boolean {
  return languageOf(path).importResolution;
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
  definitionOf: (path: string, name: string) => DefinitionFacts,
): FileInterface[] {
  const nameRows = [...importers.byName].map(([name, useCountByImporter]): FileInterface => {
    const importedBy = [...useCountByImporter.keys()].sort();
    const useCounts = { useCount: sum(useCountByImporter.values()), useCountByImporter: Object.fromEntries(useCountByImporter) };
    const hop = importers.handedOn.get(name);
    if (hop === undefined) return { path, name, ...definitionOf(path, name), importedBy, ...useCounts };
    const definedIn = hop.definition.path;
    const definedAs = hop.definition.name === null ? {} : { definedAs: hop.definition.name };
    const handedOn = { kind: "re-export", line: hop.line, endLine: hop.line, description: `from ${definedIn}`, documentation: "", signature: "" } as const;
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
