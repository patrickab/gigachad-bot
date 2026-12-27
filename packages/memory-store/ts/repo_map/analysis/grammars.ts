/**
 * Loads the tree-sitter runtime and grammars, parses text and compiles queries.
 *
 * Importing it loads no WebAssembly: the runtime and each grammar load at first use.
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

export function packageVersions(): { runtime: string; grammars: string } {
  return { runtime: installedVersion(RUNTIME_PACKAGE), grammars: installedVersion(GRAMMAR_PACKAGE) };
}

export function loadGrammar(grammar: string): Promise<Language> {
  let language = languagesByGrammar.get(grammar);
  if (language === undefined) {
    language = loadLanguage(grammar);
    languagesByGrammar.set(grammar, language);
  }
  return language;
}

/**
 * The syntax tree of `text`, or null when the runtime gives none. The caller frees it with `delete()`.
 *
 * The grammar reads `parseableText`, which must be equally long; the nodes still give the text of `text`.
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

/** Compiled once and shared by every caller: never free it. */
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

function installedVersion(packageName: string): string {
  const lookupDirectories = requireFromHere.resolve.paths(packageName) ?? [];
  const manifestPath = lookupDirectories.map((directory) => join(directory, packageName, "package.json")).find(existsSync);
  if (manifestPath === undefined) throw new RepoMapError("grammar_unavailable", `The package ${packageName} is not installed (bun install)`);
  const manifest: unknown = JSON.parse(readFileSync(manifestPath, "utf8"));
  const version = typeof manifest === "object" && manifest !== null && "version" in manifest ? manifest.version : undefined;
  if (typeof version !== "string") throw new RepoMapError("grammar_unavailable", `The package ${packageName} has no version in ${manifestPath}`);
  return version;
}
