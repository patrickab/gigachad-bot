/**
 * Lists the names each file offers, exported or imported by another file, with their definition and the files importing them.
 *
 * A name handed on through re-exports is followed to its definition, and its importers count for both files.
 */
import { languageOf, type FileAnalysis, type NameUse } from "../analysis/index.ts";
import { paragraphLine } from "../module-map/module-lines.ts";
import type { FileInterface } from "./types.ts";

type DefinitionFacts = Pick<FileInterface, "kind" | "line" | "endLine" | "description" | "documentation" | "signature">;

const UNKNOWN_DEFINITION: DefinitionFacts = { kind: "unknown", line: null, endLine: null, description: "", documentation: "", signature: "" };

interface ImportersOfFile {
  /** Offered name -> importing file -> its uses of the name. */
  byName: Map<string, Map<string, number>>;
  handedOn: Map<string, ReExportHop>;
}

interface Definition {
  path: string;
  /** Null: the whole module. */
  name: string | null;
}

/** The statement by which a file hands a name on, and the definition it leads to. */
interface ReExportHop {
  line: number;
  definition: Definition;
}

/** The rows of `askedPaths`, by default of every file, sorted by path then name; `analyses` holds the whole tree, whose files are the importers. */
export function interfaceRows(analyses: ReadonlyMap<string, FileAnalysis>, askedPaths?: ReadonlySet<string>): FileInterface[] {
  const definitionOf = definitionLookup(analyses);
  const followReExport = reExportFollower(definitionOf, analyses);
  const importersByFile = offeredNames(analyses, followReExport, askedPaths);
  const sortedPaths = [...importersByFile.keys()].sort();
  return sortedPaths.flatMap((path) => rowsOfFile(path, importersByFile.get(path)!, definitionOf));
}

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

/** Looks up how a file hands a name on; null when it defines the name itself or the definition cannot be found. */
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
    // As in the languages: a star re-export never overrides an explicit one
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
    // Only a definition found is kept: a search cut short by a cycle depends on where it started
    if (hop !== null) hops.set(key, hop);
    return hop;
  }

  return (path, name) => {
    const { kind } = definitionOf(path, name);
    const isHandedOn = kind === "re-export" || kind === "unknown";
    return isHandedOn ? hopOf(path, name, new Set()) : null;
  };
}

/** The names each asked file offers with their importers; the use of a whole module counts for no name. */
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
    // Two import statements of one binding share one use count, so it is credited once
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

function useCountLookup(nameUses: readonly NameUse[]): (path: string, name: string) => number {
  const useCounts = new Map<string, number>();
  for (const { path, name, useCount } of nameUses) {
    const key = `${path}\n${name}`;
    useCounts.set(key, (useCounts.get(key) ?? 0) + useCount);
  }
  return (path, name) => useCounts.get(`${path}\n${name}`) ?? 0;
}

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
