/**
 * Affected tests: which test files a set of changed paths can affect, or `all` with one reason (contract
 * repo-map-affected-tests). Selection only: runs no test.
 *
 * - `affectedTests` is the imperative shell: the changed set (paths, and `git diff` against `base` of ts/git.ts), the
 *   graph's files (readGraphFiles of ts/module-map/tree.ts: map files and test files) and their analyses
 *   (readTreeAnalyses of ts/notes/read.ts with those files as the tree, so imports may resolve to test helpers)
 * - `selectAffectedTests` is the pure decision over the graph and the changed set
 *   - The changed paths are looked at in sorted order; documentation is skipped, the first path a row of `all` holds
 *     for gives the reason
 *   - Python runs the `__init__.py` files above a file, pytest the `conftest.py` files above a test and vitest the
 *     `vitest.setup.ts` above a test: they count as imported by it
 *   - So do the bun and vitest configurations above a test, which count as importing the files they name for the test
 *     run. They are read, never executed: one whose files cannot be told makes every answer `all`
 *   - A graph file that parsed with errors counts as importing every changed file: its imports may be lost
 * - Where the contract names no case the answer is `all`: a wrong answer may cost a slower gate, never a missed test
 * - Reads only: creates nothing but the checkout record of resolveStore and the parse cache
 */
import { readFile } from "node:fs/promises";
import { join, posix } from "node:path";
import { loadGrammar, parse, type Node } from "./analysis/grammars.ts";
import { languageOf, type FileAnalysis, type ImportRecord, type LanguageId, type ParseOutcome } from "./analysis/index.ts";
import { unitFor } from "./analysis/languages/index.ts";
import { directoriesAbove } from "./analysis/languages/unit.ts";
import { changedPathsSince, repositoryRoot } from "./git.ts";
import { isTestFile, readGraphFiles } from "./module-map/tree.ts";
import { readTreeAnalyses } from "./notes/read.ts";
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

type TestRunner = "bun" | "vitest";

/** One file of the import graph as the decision needs it. */
export interface GraphFile {
  isTest: boolean;
  hasContent: boolean;
  /** null: not analysed (no grammar or no content). */
  outcome: ParseOutcome | null;
  /** The graph files its imports resolve to, for a test configuration also those it names for the test run. */
  imports: readonly string[];
  /** The runners whose module it imports: `bun:test`, `vitest`. */
  importedRunners: readonly TestRunner[];
  /** A test configuration that loads files nobody can name without executing it. */
  hasUnreadableSetup: boolean;
}

/** A package of the repository, as an import by its name finds it. */
interface NamedPackage {
  directory: string;
  exports: unknown;
}

/** The languages whose tests the import graph selects; a language added to ts/analysis answers `all` until added here. */
const SELECTED_LANGUAGES: ReadonlySet<LanguageId> = new Set(["typescript", "tsx", "javascript", "jsx", "python"]);
const PACKAGE_FILE_NAME = "__init__.py";
const PYTEST_SETUP_FILE_NAME = "conftest.py";
/** vitest's `setupFiles`, by the name the repositories give it. */
const VITEST_SETUP_FILE_NAME = "vitest.setup.ts";
/** Files Python and pytest load without an import statement naming them. */
const FILES_LOADED_WITHOUT_IMPORT: ReadonlySet<string> = new Set([PACKAGE_FILE_NAME, PYTEST_SETUP_FILE_NAME]);
const BUN_CONFIGURATION_FILE_NAME = "bunfig.toml";
const VITEST_CONFIGURATION_FILE_NAME = /^(vite|vitest)\.(.+\.)?(config|workspace|projects)\.[cm]?[jt]s$/;
const RUNNER_MODULES: ReadonlyMap<string, TestRunner> = new Map([
  ["bun:test", "bun"],
  ["vitest", "vitest"],
]);
/** The settings by which a vitest configuration names files to load; a value that is no path names a package or a built-in. */
const VITEST_FILE_SETTINGS: ReadonlySet<string> = new Set([
  "setupFiles",
  "globalSetup",
  "runner",
  "environment",
  "snapshotEnvironment",
  "snapshotSerializers",
  "extends",
]);
/** What an expression like `path.resolve(__dirname, "setup.ts")` may name; its strings joined are the path then. */
const PATH_BUILDING_NAMES: ReadonlySet<string> = new Set([
  ...["path", "posix", "resolve", "join"],
  ...["__dirname", "dirname", "dir", "filename", "url"],
  ...["fileURLToPath", "URL", "pathname"],
]);
const SCRIPT_FILE_EXTENSION = /\.[cm]?[jt]sx?$/;
const DOCUMENTATION_FOLDER = ".docs/";
const DOCUMENTATION_EXTENSIONS: ReadonlySet<string> = new Set([".md", ".markdown", ".txt"]);
/** Words in the path of a `.txt` that make it a pip manifest, never documentation. */
const PIP_MANIFEST_WORDS = ["requirements", "constraints"];

const NO_AFFECTED_TESTS: AffectedTests = { all: false, reason: null, tests: [] };

/** The test files the changed set of `request` can affect in the working tree of `repositoryDir`, or `all` with a reason. */
export async function affectedTests(
  repositoryDir: string,
  request: AffectedTestsRequest,
  options: Partial<StoreOptions> = {},
): Promise<AffectedTests> {
  const changedPaths = await readChangedPaths(repositoryDir, request);
  if (changedPaths.length === 0) return NO_AFFECTED_TESTS;
  const graph = await readImportGraph(repositoryDir, options);
  return selectAffectedTests(graph, changedPaths);
}

/** The paths of `request.changedPaths` and of `request.base` together, each once. */
async function readChangedPaths(repositoryDir: string, request: AffectedTestsRequest): Promise<string[]> {
  const basePaths = request.base === undefined ? [] : await changedPathsSince(repositoryDir, request.base);
  return [...new Set([...(request.changedPaths ?? []), ...basePaths])];
}

/** Every graph file of the working tree with its role, content, parse outcome and import edges. */
async function readImportGraph(repositoryDir: string, options: Partial<StoreOptions>): Promise<Map<string, GraphFile>> {
  const [root, files] = await Promise.all([repositoryRoot(repositoryDir), readGraphFiles(repositoryDir)]);
  const { analyses, filesWithContent } = await readTreeAnalyses(repositoryDir, { ...options, tree: { paths: files, excluded: [] } });
  const readText = (path: string) => readFile(join(root, path), "utf8");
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
  await addTestSetups(graph, analyses, packages, readText);
  return graph;
}

/** The files of `record`, an import of `path`; one of a script by the name of a package of the repository counts too. */
function importedFiles(path: string, record: ImportRecord, packages: ReadonlyMap<string, NamedPackage>, files: readonly string[]): string[] {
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

/** The file the package's `exports` give for `specifier`, every file of the package when they do not say; none for a foreign package. */
function filesOfPackageImport(specifier: string, packages: ReadonlyMap<string, NamedPackage>, files: readonly string[]): string[] {
  const nameSegmentCount = specifier.startsWith("@") ? 2 : 1;
  const segments = specifier.split("/");
  const namedPackage = packages.get(segments.slice(0, nameSegmentCount).join("/"));
  if (namedPackage === undefined) return [];
  const entryName = [".", ...segments.slice(nameSegmentCount)].join("/");
  const entry = isRecord(namedPackage.exports) ? namedPackage.exports[entryName] : undefined;
  const entryPath = typeof entry === "string" ? posix.join(namedPackage.directory, entry) : null;
  if (entryPath !== null && files.includes(entryPath)) return [entryPath];
  return files.filter((file) => namedPackage.directory === "." || file.startsWith(`${namedPackage.directory}/`));
}

function parsedOrNull(parseText: (text: string) => unknown, text: string): unknown {
  try {
    return parseText(text);
  } catch {
    return null;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isScript(path: string): boolean {
  const { language } = languageOf(path);
  return language !== null && language !== "python" && SELECTED_LANGUAGES.has(language);
}

/** The runner whose test runs the file `path` configures by its name, or null. */
function configuredRunner(path: string): TestRunner | null {
  const fileName = posix.basename(path);
  if (fileName === BUN_CONFIGURATION_FILE_NAME) return "bun";
  return VITEST_CONFIGURATION_FILE_NAME.test(fileName) ? "vitest" : null;
}

/** Adds to every test configuration of `graph`, and to each script one imports or extends, the files it names for the test run. */
async function addTestSetups(
  graph: Map<string, GraphFile>,
  analyses: ReadonlyMap<string, FileAnalysis>,
  packages: ReadonlyMap<string, NamedPackage>,
  readText: (path: string) => Promise<string>,
): Promise<void> {
  const files = [...graph.keys()];
  const configurations = new Set(files.filter((path) => configuredRunner(path) !== null && graph.get(path)!.hasContent));
  // The set grows while it is read: a configuration reached through another one
  for (const path of configurations) {
    const graphFile = graph.get(path)!;
    const isBroken = analyses.get(path)?.outcome === "errors" || analyses.get(path)?.outcome === "failed";
    const content = await readText(path);
    const named = isBroken ? null : isScript(path) ? await filesNamedByVitest(path, content) : filesNamedByBun(content);
    const setupFiles = named?.setupFiles.map((name) => resolveSetupFile(name, path, packages, graph));
    const extendedFiles = named?.extendedFiles.map((name) => resolveSetupFile(name, path, packages, graph));
    const loadedFiles = [...(setupFiles ?? [null]), ...(extendedFiles ?? [])];
    const knownFiles = loadedFiles.flatMap((resolved) => resolved ?? []);
    const nextConfigurations = [...graphFile.imports, ...(extendedFiles ?? []).flatMap((resolved) => resolved ?? [])];
    for (const next of nextConfigurations) if (isScript(next) && graph.get(next)!.hasContent) configurations.add(next);
    graph.set(path, {
      ...graphFile,
      imports: [...new Set([...graphFile.imports, ...knownFiles])],
      hasUnreadableSetup: loadedFiles.includes(null),
    });
  }
}

/** The names of files as a configuration holds them. */
interface NamedFiles {
  setupFiles: string[];
  /** Configurations it takes over. */
  extendedFiles: string[];
}

/** What a `bunfig.toml` preloads for a test run; null when it cannot be told. */
function filesNamedByBun(content: string): NamedFiles | null {
  const configuration = parsedOrNull(Bun.TOML.parse, content);
  if (!isRecord(configuration)) return null;
  const testPreload = isRecord(configuration.test) ? configuration.test.preload : undefined;
  const preloads = [configuration.preload, testPreload].flat().filter((preload) => preload !== undefined);
  const isReadable = preloads.every((preload) => typeof preload === "string");
  return isReadable ? { setupFiles: preloads, extendedFiles: [] } : null;
}

/** What the script `path` names under a setting of VITEST_FILE_SETTINGS; null when one has a value only an execution gives. */
async function filesNamedByVitest(path: string, content: string): Promise<NamedFiles | null> {
  const unit = unitFor(path)!;
  const tree = parse(await loadGrammar(unit.grammar), content, unit.parseableText?.(content));
  if (tree === null) return null;
  try {
    const names = tree.rootNode.descendantsOfType(["property_identifier", "shorthand_property_identifier", "string"]);
    const namedFiles: NamedFiles = { setupFiles: [], extendedFiles: [] };
    for (const name of names) {
      const setting = name!.type === "string" ? stringText(name!) : name!.text;
      const isValue = name!.type === "string" && name!.parent?.type !== "subscript_expression" && !isKeyOfPair(name!);
      if (!VITEST_FILE_SETTINGS.has(setting) || isValue) continue;
      const fileNames = isKeyOfPair(name!) ? fileNamesOf(name!.parent!.childForFieldName("value")!) : null;
      if (fileNames === null) return null;
      namedFiles[setting === "extends" ? "extendedFiles" : "setupFiles"].push(...fileNames);
    }
    return namedFiles;
  } finally {
    tree.delete();
  }
}

function isKeyOfPair(node: Node): boolean {
  return node.parent?.type === "pair" && node.parent.childForFieldName("key")?.id === node.id;
}

function stringText(node: Node): string {
  return node.text.slice(1, -1);
}

/** The file names the value `node` of a setting holds; null for one only an execution gives. */
function fileNamesOf(node: Node): string[] | null {
  switch (node.type) {
    case "string":
      return [stringText(node)];
    case "true":
    case "false":
    case "undefined":
      return [];
    case "array": {
      const items = node.namedChildren.filter((child) => child!.type !== "comment").map((child) => fileNamesOf(child!));
      return items.includes(null) ? null : items.flatMap((names) => names ?? []);
    }
    case "call_expression":
    case "member_expression":
      return builtPath(node);
    default:
      return null;
  }
}

/** The path below the configuration's folder that a call such as `path.resolve(__dirname, "setup.ts")` builds; null for any other expression. */
function builtPath(node: Node): string[] | null {
  const names = node.descendantsOfType(["identifier", "property_identifier"]);
  const pathParts = node.descendantsOfType("string").map((part) => stringText(part!));
  const isPathBuilding = names.every((name) => PATH_BUILDING_NAMES.has(name!.text)) && node.descendantsOfType("template_string").length === 0;
  return isPathBuilding && pathParts.length > 0 ? [`./${posix.join(...pathParts)}`] : null;
}

/** The graph files that `name` in the configuration `configurationPath` means, none for a foreign package; null for a file that is not there. */
function resolveSetupFile(
  name: string,
  configurationPath: string,
  packages: ReadonlyMap<string, NamedPackage>,
  graph: ReadonlyMap<string, GraphFile>,
): string[] | null {
  const files = new Set(graph.keys());
  const scriptBeside = posix.join(posix.dirname(configurationPath), "configuration.ts");
  const candidatesOf = unitFor(scriptBeside)!.resolution!.resolverFor(scriptBeside, files, new Map());
  const isRelative = /^\.\.?(\/|$)/.test(name);
  for (const candidate of name.startsWith("/") ? [] : candidatesOf(isRelative ? name : `./${name}`)) {
    if (files.has(candidate)) return [candidate];
  }
  const packageFiles = filesOfPackageImport(name, packages, [...files]);
  if (packageFiles.length > 0) return packageFiles;
  const isFilePath = isRelative || name.startsWith("/") || SCRIPT_FILE_EXTENSION.test(name);
  return isFilePath ? null : [];
}

/** The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that needs it. */
export function selectAffectedTests(graph: ReadonlyMap<string, GraphFile>, changedPaths: Iterable<string>): AffectedTests {
  const changedSourcePaths = [...new Set(changedPaths)].sort().filter((path) => !isDocumentation(path));
  if (changedSourcePaths.length === 0) return NO_AFFECTED_TESTS;

  const configurationsByTest = testConfigurations(graph);
  const unreadableSetups = [...graph.keys()].filter((path) => graph.get(path)!.hasUnreadableSetup);
  const startPaths = [...changedSourcePaths, ...filesParsedWithErrors(graph), ...unreadableSetups];
  const reaching = filesReaching(graph, configurationsByTest, startPaths);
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
function testConfigurations(graph: ReadonlyMap<string, GraphFile>): Map<string, string[]> {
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

/** Whether `path` is documentation by its path alone: under `.docs/` or Markdown or text, never test data or a pip manifest. */
function isDocumentation(path: string): boolean {
  if (isTestFile(path)) return false;
  const extension = posix.extname(path).toLowerCase();
  const lowerCasePath = path.toLowerCase();
  const isPipManifest = extension === ".txt" && PIP_MANIFEST_WORDS.some((word) => lowerCasePath.includes(word));
  if (isPipManifest) return false;
  return path.startsWith(DOCUMENTATION_FOLDER) || DOCUMENTATION_EXTENSIONS.has(extension);
}

/** Why a changed `path` makes the answer `all`; null when the import graph can tell what it affects. */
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

/** The files of `graph` that loading `path` runs without an import naming them. */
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

/** `startPaths` and every graph file that loads one of them, directly or through any number of files. */
function filesReaching(
  graph: ReadonlyMap<string, GraphFile>,
  configurationsByTest: ReadonlyMap<string, readonly string[]>,
  startPaths: readonly string[],
): Set<string> {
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
