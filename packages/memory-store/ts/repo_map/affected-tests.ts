/**
 * Selects the test files that a set of changed paths can affect through the import graph and the bun and vitest
 * configurations, or answers `all` with a reason where they cannot tell. Documentation and type-only imports affect
 * nothing. Runs no test. Also reads that graph, of the working tree or a commit, and walks it for other readers.
 */
import { readFile } from "node:fs/promises";
import { join, posix } from "node:path";
import { isRecord } from "../plugin-kit.ts";
import { languageOf, type FileAnalysis, type ImportRecord, type LanguageId } from "./analysis/index.ts";
import { changedPathsSince, fileContentsAt, repositoryRoot } from "./git.ts";
import { isTestFile, readGraphFiles } from "./module-map/tree.ts";
import { readTreeAnalyses } from "./notes/read.ts";
import type { NotesReadOptions } from "./notes/types.ts";
import { directoriesAbove } from "./paths.ts";
import { addTestSetups, configuredRunner, isScript, parsedOrNull, SCRIPT_LANGUAGES, type GraphFile, type TestRunner } from "./test-setups.ts";
import type { StoreOptions } from "./types.ts";

export interface AffectedTestsRequest {
  /** Changed files as repository-relative POSIX paths (no leading `./`, never absolute). */
  changedPaths?: readonly string[];
  /** A commit: every path that differs between it and the working tree is changed as well. */
  base?: string;
}

export type AffectedTests = ({ all: false; reason: null; tests: string[] } | { all: true; reason: string; tests: [] }) & {
  /** The tests whose bun or vitest configuration is a changed file, loads one or cannot be read; absent when there are none. */
  bySetup?: string[];
};

export interface ImportGraph {
  /** Every file of the graph with what it loads at run time. */
  files: Map<string, GraphFile>;
  /** The analyses the graph was built from; an import by a package's name is unresolved in them. */
  analyses: Map<string, FileAnalysis>;
  /** The file the `exports` of a package of the repository name for `specifier`, null when they name none. */
  packageEntryOf: (specifier: string) => string | null;
}

/** A package of the repository, as an import by its name finds it. */
interface NamedPackage {
  directory: string;
  exports: unknown;
}

/** Any other language answers `all`. */
const SELECTED_LANGUAGES: ReadonlySet<LanguageId> = new Set([...SCRIPT_LANGUAGES, "python"]);
const PACKAGE_FILE_NAME = "__init__.py";
const PYTEST_SETUP_FILE_NAME = "conftest.py";
/** vitest's `setupFiles`, by the name the repositories give it. */
const VITEST_SETUP_FILE_NAME = "vitest.setup.ts";
/** Files Python and pytest load without an import statement naming them. */
const FILES_LOADED_WITHOUT_IMPORT: ReadonlySet<string> = new Set([PACKAGE_FILE_NAME, PYTEST_SETUP_FILE_NAME]);
const RUNNER_MODULES: ReadonlyMap<string, TestRunner> = new Map([
  ["bun:test", "bun"],
  ["vitest", "vitest"],
]);
const DOCUMENTATION_FOLDER = ".docs/";
const DOCUMENTATION_EXTENSIONS: ReadonlySet<string> = new Set([".md", ".markdown", ".txt"]);
/** A `.txt` with one of these in its path is a pip manifest, not documentation. */
const PIP_MANIFEST_WORDS = ["requirements", "constraints"];

const NO_AFFECTED_TESTS: AffectedTests = { all: false, reason: null, tests: [] };

export async function affectedTests(
  repositoryDir: string,
  request: AffectedTestsRequest,
  options: Partial<StoreOptions> = {},
): Promise<AffectedTests> {
  const changedPaths = await readChangedPaths(repositoryDir, request);
  if (changedPaths.length === 0) return NO_AFFECTED_TESTS;
  const { files } = await readImportGraph(repositoryDir, options);
  return selectAffectedTests(files, changedPaths);
}

async function readChangedPaths(repositoryDir: string, request: AffectedTestsRequest): Promise<string[]> {
  const basePaths = request.base === undefined ? [] : await changedPathsSince(repositoryDir, request.base);
  return [...new Set([...(request.changedPaths ?? []), ...basePaths])];
}

export async function readImportGraph(repositoryDir: string, options: NotesReadOptions = {}): Promise<ImportGraph> {
  const [root, files] = await Promise.all([repositoryRoot(repositoryDir), readGraphFiles(repositoryDir, options.commit)]);
  const { analyses, filesWithContent } = await readTreeAnalyses(repositoryDir, { ...options, tree: { paths: files, excluded: [] } });
  const readText = async (path: string) =>
    options.commit === undefined
      ? readFile(join(root, path), "utf8")
      : (await fileContentsAt(repositoryDir, options.commit, [path])).get(path)!;
  const packages = await readNamedPackages([...filesWithContent], readText);
  const graph = new Map(
    files.map((path) => {
      const imports = analyses.get(path)?.imports ?? [];
      const graphFile: GraphFile = {
        isTest: isTestFile(path),
        hasContent: filesWithContent.has(path),
        outcome: analyses.get(path)?.outcome ?? null,
        imports: [...new Set(imports.flatMap((record) => importedFiles(path, record, packages, files)))],
        importedRunners: imports.flatMap(({ specifier }) => RUNNER_MODULES.get(specifier) ?? []),
        hasUnreadableSetup: false,
      };
      return [path, graphFile] as const;
    }),
  );
  await addTestSetups(graph, analyses, (specifier) => filesOfPackageImport(specifier, packages, files), readText);
  const packageEntryOf = (specifier: string) => packageImportOf(specifier, packages, files)?.entryFile ?? null;
  return { files: graph, analyses, packageEntryOf };
}

/** The files `record`, an import of `path`, loads at run time; a script's may name a package of the repository. */
function importedFiles(path: string, record: ImportRecord, packages: ReadonlyMap<string, NamedPackage>, files: readonly string[]): string[] {
  if (record.isTypeOnly) return [];
  if (record.resolved.length > 0 || !isScript(path)) return record.resolved;
  return filesOfPackageImport(record.specifier, packages, files);
}

/** The packages of the repository by their name; a manifest without one or that is no JSON names none. */
async function readNamedPackages(files: readonly string[], readText: (path: string) => Promise<string>): Promise<Map<string, NamedPackage>> {
  const packages = new Map<string, NamedPackage>();
  for (const path of files.filter((file) => posix.basename(file) === "package.json")) {
    const manifest = parsedOrNull(JSON.parse, await readText(path));
    if (isRecord(manifest) && typeof manifest.name === "string") {
      packages.set(manifest.name, { directory: posix.dirname(path), exports: manifest.exports });
    }
  }
  return packages;
}

/** The package of the repository that `specifier` names and the file its `exports` give for it; null for a foreign package. */
function packageImportOf(
  specifier: string,
  packages: ReadonlyMap<string, NamedPackage>,
  files: readonly string[],
): { directory: string; entryFile: string | null } | null {
  const nameSegmentCount = specifier.startsWith("@") ? 2 : 1;
  const segments = specifier.split("/");
  const namedPackage = packages.get(segments.slice(0, nameSegmentCount).join("/"));
  if (namedPackage === undefined) return null;
  const entryName = [".", ...segments.slice(nameSegmentCount)].join("/");
  const entry = isRecord(namedPackage.exports) ? namedPackage.exports[entryName] : undefined;
  const entryPath = typeof entry === "string" ? posix.join(namedPackage.directory, entry) : null;
  const entryFile = entryPath !== null && files.includes(entryPath) ? entryPath : null;
  return { directory: namedPackage.directory, entryFile };
}

/** The file the package's `exports` give for `specifier`, every file of the package when they do not say; none for a foreign package. */
function filesOfPackageImport(specifier: string, packages: ReadonlyMap<string, NamedPackage>, files: readonly string[]): string[] {
  const packageImport = packageImportOf(specifier, packages, files);
  if (packageImport === null) return [];
  const { directory, entryFile } = packageImport;
  if (entryFile !== null) return [entryFile];
  return files.filter((file) => directory === "." || file.startsWith(`${directory}/`));
}

/** The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that needs it. */
export function selectAffectedTests(graph: ReadonlyMap<string, GraphFile>, changedPaths: Iterable<string>): AffectedTests {
  const changedSourcePaths = [...new Set(changedPaths)].sort().filter((path) => !isDocumentation(path));
  if (changedSourcePaths.length === 0) return NO_AFFECTED_TESTS;

  const configurationsByTest = testConfigurations(graph);
  const loaders = loadersByPath(graph, configurationsByTest);
  const unreadableSetups = [...graph.keys()].filter((path) => graph.get(path)!.hasUnreadableSetup);
  // A file parsed with errors may have lost imports, so it counts as importing every changed file
  const startPaths = [...changedSourcePaths, ...filesParsedWithErrors(graph), ...unreadableSetups];
  const reaching = filesReaching(loaders, startPaths);
  const testsBySetup = [...configurationsByTest].filter(([, configurations]) => configurations.some((path) => reaching.has(path)));
  const bySetup = testsBySetup.map(([path]) => path).sort();
  return { ...answerFor(graph, changedSourcePaths, unreadableSetups, reaching), ...(bySetup.length > 0 && { bySetup }) };
}

function answerFor(
  graph: ReadonlyMap<string, GraphFile>,
  changedSourcePaths: readonly string[],
  unreadableSetups: readonly string[],
  reaching: ReadonlySet<string>,
): AffectedTests {
  for (const path of changedSourcePaths) {
    const reason = reasonForAll(graph, path);
    if (reason !== null) return { all: true, reason: `${path}: ${reason}`, tests: [] };
  }
  const [unreadableSetup] = unreadableSetups;
  if (unreadableSetup !== undefined) {
    return { all: true, reason: `${unreadableSetup}: a test configuration whose setup files cannot be read`, tests: [] };
  }
  const tests = [...reaching].filter((path) => graph.get(path)?.isTest).sort();
  return { all: false, reason: null, tests };
}

/** The bun and vitest configurations each test of `graph` may run with: those above it, unless it imports the other runner. */
export function testConfigurations(graph: ReadonlyMap<string, GraphFile>): Map<string, string[]> {
  const configurationsByDirectory = Map.groupBy(
    [...graph.keys()].filter((path) => configuredRunner(path) !== null),
    (path) => posix.dirname(path),
  );
  const configurationsByTest = new Map<string, string[]>();
  for (const [path, { isTest, importedRunners }] of graph) {
    if (!isTest || !isScript(path)) continue;
    const above = directoriesAbove(path).flatMap((directory) => configurationsByDirectory.get(directory) ?? []);
    const hasVitestAbove = above.some((configuration) => configuredRunner(configuration) === "vitest");
    // Without a vitest configuration bun may run a test that imports vitest: it answers for that module too
    const isOnlyVitests = importedRunners.includes("vitest") && hasVitestAbove;
    const configurations = above.filter((configuration) =>
      configuredRunner(configuration) === "bun" ? !isOnlyVitests : !importedRunners.includes("bun"),
    );
    if (configurations.length > 0) configurationsByTest.set(path, configurations);
  }
  return configurationsByTest;
}

/** By the path alone: under `.docs/`, or Markdown or text, but never a test file or a pip manifest. */
function isDocumentation(path: string): boolean {
  if (isTestFile(path)) return false;
  const extension = posix.extname(path).toLowerCase();
  const lowerCasePath = path.toLowerCase();
  const isPipManifest = extension === ".txt" && PIP_MANIFEST_WORDS.some((word) => lowerCasePath.includes(word));
  if (isPipManifest) return false;
  return path.startsWith(DOCUMENTATION_FOLDER) || DOCUMENTATION_EXTENSIONS.has(extension);
}

/** Null when the import graph can tell what `path` affects. */
function reasonForAll(graph: ReadonlyMap<string, GraphFile>, path: string): string | null {
  const graphFile = graph.get(path);
  if (graphFile === undefined) {
    return "no tracked file of the import graph (untracked, removed, excluded by .repomapignore, a directory or not repository-relative)";
  }
  if (!graphFile.hasContent) return "no content on disk (deleted or no regular file)";
  const { language } = languageOf(path);
  if (language === null) return "a file of unknown language";
  if (!SELECTED_LANGUAGES.has(language)) return `a ${language} file, whose tests the import graph does not select`;
  if (configuredRunner(path) !== null) return "a test configuration";
  if (FILES_LOADED_WITHOUT_IMPORT.has(posix.basename(path))) return "loaded by Python or pytest without an import naming it";
  if (isParsedWithErrors(graphFile)) return "parsed with errors, its imports may be lost";
  return null;
}

function isParsedWithErrors(graphFile: GraphFile): boolean {
  return graphFile.outcome === "errors" || graphFile.outcome === "failed";
}

function filesParsedWithErrors(graph: ReadonlyMap<string, GraphFile>): string[] {
  return [...graph].filter(([, graphFile]) => isParsedWithErrors(graphFile)).map(([path]) => path);
}

/** `__init__.py`, `conftest.py` and vitest setup files that run when `path` is loaded. */
function filesLoadedWithoutImport(graph: ReadonlyMap<string, GraphFile>, path: string, isTest: boolean): string[] {
  const fileNames = namesLoadedWithoutImport(path, isTest);
  return directoriesAbove(path)
    .flatMap((directory) => fileNames.map((fileName) => posix.join(directory, fileName)))
    .filter((loadedPath) => loadedPath !== path && graph.has(loadedPath));
}

function namesLoadedWithoutImport(path: string, isTest: boolean): string[] {
  if (languageOf(path).language === "python") return isTest ? [PACKAGE_FILE_NAME, PYTEST_SETUP_FILE_NAME] : [PACKAGE_FILE_NAME];
  return isTest ? [VITEST_SETUP_FILE_NAME] : [];
}

/** For each file the files that load it directly: by an import, or as a setup or configuration of a test. */
export function loadersByPath(
  graph: ReadonlyMap<string, GraphFile>,
  configurationsByTest: ReadonlyMap<string, readonly string[]>,
): Map<string, string[]> {
  const importersByPath = new Map<string, string[]>();
  for (const [path, graphFile] of graph) {
    const loadedPaths = [
      ...graphFile.imports,
      ...filesLoadedWithoutImport(graph, path, graphFile.isTest),
      ...(configurationsByTest.get(path) ?? []),
    ];
    for (const loaded of loadedPaths) {
      const importers = importersByPath.get(loaded) ?? [];
      importers.push(path);
      importersByPath.set(loaded, importers);
    }
  }
  return importersByPath;
}

/** `startPaths` and every file that loads one of them, directly or indirectly. */
export function filesReaching(importersByPath: ReadonlyMap<string, readonly string[]>, startPaths: readonly string[]): Set<string> {
  const reaching = new Set(startPaths);
  const pending = [...startPaths];
  for (let path = pending.pop(); path !== undefined; path = pending.pop()) {
    for (const importer of importersByPath.get(path) ?? []) {
      if (reaching.has(importer)) continue;
      reaching.add(importer);
      pending.push(importer);
    }
  }
  return reaching;
}
