/**
 * Answers who uses a file, computed from the code of the working tree or a commit: its importers, the users of each
 * name it offers and the tests that load it. A use inside the file itself, by a dynamic path or a mocked module path does not show.
 */
import { filesReaching, loadersByPath, readImportGraph, testConfigurations, type ImportGraph } from "./affected-tests.ts";
import type { FileAnalysis, ImportRecord, ReExport } from "./analysis/index.ts";
import { interfaceRows } from "./notes/interfaces.ts";
import type { FileInterface, NotesReadOptions } from "./notes/types.ts";
import { compareCodeUnits } from "./paths.ts";
import { isScript } from "./test-setups.ts";

export interface ExportUsage {
  /** The row `interfaceRows` gives for the name over the whole import graph, tests included. */
  row: FileInterface;
  /** The files that use the name, through a re-export or a package name too; without those that only hand it on. Sorted. */
  usedBy: string[];
  /** The files that re-export the name, `export *` included. Sorted. */
  handedOnBy: string[];
}

export interface FileUsage {
  path: string;
  /** Every import of the file: tests, type-only imports and imports by package name included. Sorted, never the file itself. */
  importedBy: string[];
  /** One per name the file offers; most `usedBy` first, then by name. Empty for a file without a grammar. */
  exports: ExportUsage[];
  /** Files importing the file without naming what they take: a namespace, a Python module import, `import("./x")`, a side-effect import, `export * as ns`. Any export may be used there. Sorted. */
  wholeFileImportedBy: string[];
  /** Test files that import the file for run time or use one of its names through a re-export. Sorted. */
  tests: string[];
  /** Further test files that load the file at run time only through other files. */
  indirectTestCount: number;
}

/** The import statements that reach one file, by the importing file. */
type ImportsOfFile = Map<string, ImportRecord[]>;

interface HandOn {
  importer: string;
  analysis: FileAnalysis;
  reExport: ReExport;
}

/** The usage of those `paths` that are files of the import graph (`readGraphFiles`), test files included; another path has no entry. */
export async function readFileUsages(
  repositoryDir: string,
  paths: readonly string[],
  options: NotesReadOptions = {},
): Promise<Map<string, FileUsage>> {
  const graph = await readImportGraph(repositoryDir, options);
  const askedPaths = new Set(paths.filter((path) => graph.files.has(path)));
  if (askedPaths.size === 0) return new Map();

  const analyses = withPackageImportsResolved(graph);
  const rowsByPath = Map.groupBy(interfaceRows(analyses, askedPaths), (row) => row.path);
  const importsByPath = importsOfFiles(analyses, askedPaths);
  const handOnsByPath = handOnsByTarget(analyses);
  const loaders = loadersByPath(graph.files, testConfigurations(graph.files));

  const usages = [...askedPaths].map((path) => {
    const imports = importsByPath.get(path)!;
    const exports = exportUsages(rowsByPath.get(path) ?? [], handOnsByPath, analyses);
    const reaching = filesReaching(loaders, [path]);
    const tests = testsOf(imports, exports, reaching, graph);
    const loadingTests = [...reaching].filter((file) => file !== path && graph.files.get(file)!.isTest);
    const usage: FileUsage = {
      path,
      importedBy: [...imports.keys()].sort(),
      exports,
      wholeFileImportedBy: wholeFileImporters(path, imports, analyses),
      tests,
      indirectTestCount: loadingTests.filter((test) => !tests.includes(test)).length,
    };
    return [path, usage] as const;
  });
  return new Map(usages);
}

/** The graph's analyses with each script's import by a package's name resolved to the file the package names. */
function withPackageImportsResolved({ analyses, packageEntryOf }: ImportGraph): Map<string, FileAnalysis> {
  const resolved = [...analyses].map(([path, analysis]) => {
    if (!isScript(path)) return [path, analysis] as const;
    const imports = analysis.imports.map((record) => {
      if (record.resolved.length > 0) return record;
      const entryFile = packageEntryOf(record.specifier);
      return entryFile === null || entryFile === path ? record : { ...record, resolved: [entryFile] };
    });
    return [path, { ...analysis, imports }] as const;
  });
  return new Map(resolved);
}

function importsOfFiles(analyses: ReadonlyMap<string, FileAnalysis>, paths: ReadonlySet<string>): Map<string, ImportsOfFile> {
  const importsByPath = new Map<string, ImportsOfFile>([...paths].map((path) => [path, new Map()]));
  for (const [importer, analysis] of analyses) {
    for (const record of analysis.imports) {
      for (const imported of record.resolved) {
        const imports = importsByPath.get(imported);
        imports?.set(importer, [...(imports.get(importer) ?? []), record]);
      }
    }
  }
  return importsByPath;
}

/** Every re-export of the tree, by the file it takes from. */
function handOnsByTarget(analyses: ReadonlyMap<string, FileAnalysis>): Map<string, HandOn[]> {
  const handOns = [...analyses].flatMap(([importer, analysis]) =>
    analysis.reExports.map((reExport): HandOn => ({ importer, analysis, reExport })),
  );
  return Map.groupBy(handOns, (handOn) => handOn.reExport.path);
}

function exportUsages(
  rows: readonly FileInterface[],
  handOnsByPath: ReadonlyMap<string, HandOn[]>,
  analyses: ReadonlyMap<string, FileAnalysis>,
): ExportUsage[] {
  const usages = rows.map((row): ExportUsage => {
    const handedOnBy = filesHandingOn(row.path, row.name, handOnsByPath);
    const usedBy = row.importedBy.filter((importer) => row.useCountByImporter[importer]! > 0 || !handedOnBy.includes(importer));
    return { row, usedBy, handedOnBy };
  });
  return usages.sort((first, second) => second.usedBy.length - first.usedBy.length || compareCodeUnits(first.row.name, second.row.name));
}

/** The files that re-export the name `name` of `path`, directly or through one another. */
function filesHandingOn(path: string, name: string, handOnsByPath: ReadonlyMap<string, HandOn[]>): string[] {
  const handingOn = new Set<string>();
  const offers = [{ path, name }];
  const visited = new Set<string>();
  for (const offer of offers) {
    for (const handOn of handOnsByPath.get(offer.path) ?? []) {
      const offeredAs = nameHandedOn(handOn, offer.name);
      const key = `${handOn.importer}\n${offeredAs}`;
      if (offeredAs === null || visited.has(key) || handOn.importer === path) continue;
      visited.add(key);
      handingOn.add(handOn.importer);
      offers.push({ path: handOn.importer, name: offeredAs });
    }
  }
  return [...handingOn].sort();
}

/** The name under which `handOn` offers `name` of the file it takes from, or null when it does not. */
function nameHandedOn({ importer, analysis, reExport }: HandOn, name: string): string | null {
  const isStar = reExport.name === null && reExport.exportedName === null;
  if (isStar) {
    // As in the languages: a star never overrides a definition of the file's own, and passes no default on
    const definesItself = analysis.definitions.some((definition) => definition.name === name && definition.kind !== "re-export");
    return definesItself || name === "default" ? null : name;
  }
  if (reExport.name !== name) return null;
  if (isScript(importer)) return reExport.exportedName;
  // Every Python `from` import binds a name others could take: one the file uses itself counts only when `__all__` lists it
  const isUsed = analysis.nameUses.some((use) => use.path === reExport.path && use.name === name && use.useCount > 0);
  const isListed = analysis.definitions.some((definition) => definition.name === reExport.exportedName && definition.exported);
  return isUsed && !isListed ? null : reExport.exportedName;
}

function wholeFileImporters(path: string, imports: ImportsOfFile, analyses: ReadonlyMap<string, FileAnalysis>): string[] {
  const takesWholeFile = (importer: string, record: ImportRecord) => {
    if (record.names.length > 0) return false;
    // A script's plain `export *` hands every name on without using one
    const isStarReExport =
      isScript(importer) &&
      analyses
        .get(importer)!
        .reExports.some((reExport) => reExport.path === path && reExport.line === record.line && reExport.exportedName === null);
    return !isStarReExport;
  };
  return [...imports]
    .filter(([importer, records]) => records.some((record) => takesWholeFile(importer, record)))
    .map(([importer]) => importer)
    .sort();
}

/** The tests importing the file for run time, and those that reach it at run time to use a name they take elsewhere. */
function testsOf(imports: ImportsOfFile, exports: readonly ExportUsage[], reaching: ReadonlySet<string>, graph: ImportGraph): string[] {
  const runTimeImporters = [...imports].filter(([, records]) => records.some((record) => !record.isTypeOnly)).map(([importer]) => importer);
  const usersThroughReExports = exports.flatMap((usage) => usage.usedBy).filter((user) => !imports.has(user) && reaching.has(user));
  const loaders = new Set([...runTimeImporters, ...usersThroughReExports]);
  return [...loaders].filter((file) => graph.files.get(file)!.isTest).sort();
}
