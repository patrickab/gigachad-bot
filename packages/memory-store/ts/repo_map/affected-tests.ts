/**
 * Selects the test files that a set of changed paths can affect through the import graph, or answers `all` with a
 * reason where the graph cannot tell; documentation affects nothing. Runs no test.
 */
import { posix } from "node:path";
import { languageOf, type LanguageId, type ParseOutcome } from "./analysis/index.ts";
import { directoriesAbove } from "./analysis/languages/unit.ts";
import { changedPathsSince } from "./git.ts";
import { isTestFile, readGraphFiles } from "./module-map/tree.ts";
import { readTreeAnalyses } from "./notes/read.ts";
import type { StoreOptions } from "./types.ts";

export interface AffectedTestsRequest {
  /** Changed files as repository-relative POSIX paths (no leading `./`, never absolute). */
  changedPaths?: readonly string[];
  /** A commit: every path that differs between it and the working tree is changed as well. */
  base?: string;
}

export type AffectedTests =
  | { all: false; reason: null; tests: string[] }
  | { all: true; reason: string; tests: [] };

export interface GraphFile {
  isTest: boolean;
  hasContent: boolean;
  /** null: not analysed (no grammar or no content). */
  outcome: ParseOutcome | null;
  imports: readonly string[];
}

/** Any other language answers `all`. */
const SELECTED_LANGUAGES: ReadonlySet<LanguageId> = new Set(["typescript", "tsx", "javascript", "jsx", "python"]);
const PACKAGE_FILE_NAME = "__init__.py";
const PYTEST_SETUP_FILE_NAME = "conftest.py";
/** vitest's `setupFiles`, by the name the repositories give it. */
const VITEST_SETUP_FILE_NAME = "vitest.setup.ts";
/** Files Python and pytest load without an import statement naming them. */
const FILES_LOADED_WITHOUT_IMPORT: ReadonlySet<string> = new Set([PACKAGE_FILE_NAME, PYTEST_SETUP_FILE_NAME]);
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
  const graph = await readImportGraph(repositoryDir, options);
  return selectAffectedTests(graph, changedPaths);
}

async function readChangedPaths(repositoryDir: string, request: AffectedTestsRequest): Promise<string[]> {
  const basePaths = request.base === undefined ? [] : await changedPathsSince(repositoryDir, request.base);
  return [...new Set([...(request.changedPaths ?? []), ...basePaths])];
}

async function readImportGraph(repositoryDir: string, options: Partial<StoreOptions>): Promise<Map<string, GraphFile>> {
  const files = await readGraphFiles(repositoryDir);
  const { analyses, filesWithContent } = await readTreeAnalyses(repositoryDir, { ...options, tree: { paths: files, excluded: [] } });
  return new Map(
    files.map((path) => {
      const analysis = analyses.get(path);
      const resolvedPaths = analysis?.imports.flatMap((record) => record.resolved) ?? [];
      const graphFile: GraphFile = {
        isTest: isTestFile(path),
        hasContent: filesWithContent.has(path),
        outcome: analysis?.outcome ?? null,
        imports: [...new Set(resolvedPaths)],
      };
      return [path, graphFile] as const;
    }),
  );
}

/** The reason for `all` is that of the first path in sorted order that needs it. */
export function selectAffectedTests(graph: ReadonlyMap<string, GraphFile>, changedPaths: Iterable<string>): AffectedTests {
  const changedSourcePaths = [...new Set(changedPaths)].sort().filter((path) => !isDocumentation(path));
  for (const path of changedSourcePaths) {
    const reason = reasonForAll(graph, path);
    if (reason !== null) return { all: true, reason: `${path}: ${reason}`, tests: [] };
  }
  if (changedSourcePaths.length === 0) return NO_AFFECTED_TESTS;

  // A file parsed with errors may have lost imports, so it counts as importing every changed file
  const reaching = filesReaching(graph, [...changedSourcePaths, ...filesParsedWithErrors(graph)]);
  const tests = [...reaching].filter((path) => graph.get(path)!.isTest).sort();
  return { all: false, reason: null, tests };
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

/** `startPaths` and every file that loads one of them, directly or indirectly. */
function filesReaching(graph: ReadonlyMap<string, GraphFile>, startPaths: readonly string[]): Set<string> {
  const importersByPath = new Map<string, string[]>();
  for (const [path, graphFile] of graph) {
    for (const loaded of [...graphFile.imports, ...filesLoadedWithoutImport(graph, path, graphFile.isTest)]) {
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
