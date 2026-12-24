/**
 * The tree-sitter runtime and its grammars: the only code that imports web-tree-sitter and locates @vscode/tree-sitter-wasm.
 *
 * - Lazy: importing this module loads no WebAssembly; the runtime and a grammar load at their first use, once per process
 * - Grammars are found by module resolution from this file, so they load when repo-map is a dependency of another project
 * - A grammar that cannot be loaded is an install defect: RepoMapError "grammar_unavailable"
 * - Callers own the tree `parse` gives: free it with `delete()`
 * - This module owns every query `sharedQuery` gives: each is compiled once per process and grammar and lives as long
 *   as the process; callers never free one. Compiling is most of a file's extraction time, so it is never per file
 */
import { existsSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { Language, Parser, Query, type Tree } from "web-tree-sitter";
import { RepoMapError } from "../types.ts";

export type { Language, Node, Query, QueryMatch, Tree } from "web-tree-sitter";

const requireFromHere = createRequire(import.meta.url);
const RUNTIME_PACKAGE = "web-tree-sitter";
const GRAMMAR_PACKAGE = "@vscode/tree-sitter-wasm";

let runtimeReady: Promise<void> | null = null;
const languagesByGrammar = new Map<string, Promise<Language>>();
const queriesByLanguage = new Map<Language, Map<string, Query>>();

/** The installed versions of the runtime and grammar packages, as a cache key needs them. */
export function packageVersions(): { runtime: string; grammars: string } {
  return { runtime: installedVersion(RUNTIME_PACKAGE), grammars: installedVersion(GRAMMAR_PACKAGE) };
}

/** The grammar `tree-sitter-<grammar>.wasm`, loaded once per process. */
export function loadGrammar(grammar: string): Promise<Language> {
  let language = languagesByGrammar.get(grammar);
  if (language === undefined) {
    language = loadLanguage(grammar);
    languagesByGrammar.set(grammar, language);
  }
  return language;
}

/**
 * The syntax tree of `text`, or null when the runtime gives none.
 *
 * `parseableText` is what the grammar reads in place of `text`, equally long so that positions hold for both; the nodes
 * of the tree still give the text of `text`.
 */
export function parse(language: Language, text: string, parseableText = text): Tree | null {
  if (parseableText.length !== text.length) {
    throw new Error(`The parseable text must be as long as the text (${text.length}), got ${parseableText.length}`);
  }
  const parser = new Parser();
  // The tree keeps the callback it was parsed with and reads its nodes' text through it
  let readText = parseableText;
  try {
    parser.setLanguage(language);
    const tree = parser.parse((index) => readText.slice(index));
    readText = text;
    return tree;
  } finally {
    parser.delete();
  }
}

/** The query `source` compiled against `language`, compiled at its first use and shared by every later caller. */
export function sharedQuery(language: Language, source: string): Query {
  let queriesBySource = queriesByLanguage.get(language);
  if (queriesBySource === undefined) {
    queriesBySource = new Map();
    queriesByLanguage.set(language, queriesBySource);
  }
  let query = queriesBySource.get(source);
  if (query === undefined) {
    query = new Query(language, source);
    queriesBySource.set(source, query);
  }
  return query;
}

async function loadLanguage(grammar: string): Promise<Language> {
  const grammarFile = `tree-sitter-${grammar}.wasm`;
  try {
    runtimeReady ??= Parser.init();
    await runtimeReady;
    return await Language.load(requireFromHere.resolve(`${GRAMMAR_PACKAGE}/wasm/${grammarFile}`));
  } catch (error) {
    languagesByGrammar.delete(grammar);
    const reason = error instanceof Error ? error.message : String(error);
    throw new RepoMapError(
      "grammar_unavailable",
      `Cannot load the grammar ${grammarFile} (${reason}); expected the packages ${RUNTIME_PACKAGE} and ${GRAMMAR_PACKAGE} to be installed (bun install)`,
    );
  }
}

/** The version of an installed package, from the package.json of the directory module resolution finds it in. */
function installedVersion(packageName: string): string {
  const lookupDirectories = requireFromHere.resolve.paths(packageName) ?? [];
  const manifestPath = lookupDirectories.map((directory) => join(directory, packageName, "package.json")).find(existsSync);
  if (manifestPath === undefined) throw new RepoMapError("grammar_unavailable", `The package ${packageName} is not installed (bun install)`);
  const manifest: unknown = JSON.parse(readFileSync(manifestPath, "utf8"));
  const version = typeof manifest === "object" && manifest !== null && "version" in manifest ? manifest.version : undefined;
  if (typeof version !== "string") throw new RepoMapError("grammar_unavailable", `The package ${packageName} has no version in ${manifestPath}`);
  return version;
}
