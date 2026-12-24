/**
 * Tests of the analysis entry: language support per path, grammar loading, query compilation and the outcome
 * of files without a grammar. Language-specific extraction and syntax errors are tested by the fixture suites.
 */
import { expect, test } from "bun:test";
import { loadGrammar, parse, sharedQuery } from "./grammars.ts";
import { analyseFiles, languageOf } from "./index.ts";
import { LANGUAGE_UNITS } from "./languages/index.ts";
import type { FileAnalysis, LanguageSupport } from "./types.ts";

const CONTEXT = { files: new Set<string>(), configs: new Map<string, string>(), storeDirectory: null };

async function analyse(path: string, content: string): Promise<FileAnalysis> {
  return (await analyseFiles([{ path, content }], CONTEXT)).get(path)!;
}

function expectNothingExtracted(analysis: FileAnalysis): void {
  expect([analysis.imports, analysis.definitions, analysis.reExports, analysis.nameUses]).toEqual([[], [], [], []]);
}

test.each<[string, LanguageSupport]>([
  ["src/a.ts", { language: "typescript", grammar: true, importResolution: true, codeFence: "ts" }],
  ["src/a.rs", { language: "rust", grammar: true, importResolution: true, codeFence: "rust" }],
  ["README.md", { language: null, grammar: false, importResolution: false }],
  ["Makefile", { language: null, grammar: false, importResolution: false }],
])("languageOf(%p)", (path, support) => {
  expect(languageOf(path)).toEqual(support);
});

test("every registered grammar loads and parses a small text", async () => {
  for (const unit of LANGUAGE_UNITS) {
    const tree = parse(await loadGrammar(unit.grammar), "x\n");
    expect(tree, unit.grammar).not.toBeNull();
    tree!.delete();
  }
});

test("every unit's queries compile against its grammar", async () => {
  for (const unit of LANGUAGE_UNITS) {
    const language = await loadGrammar(unit.grammar);
    for (const source of Object.values(unit.queries ?? {})) sharedQuery(language, source);
  }
});

test("a file of unknown language gives empty lists and outcome no-grammar", async () => {
  const analysis = await analyse("notes.txt", "import { a } from './b';\n");
  expect(analysis.support.language).toBeNull();
  expect(analysis.outcome).toBe("no-grammar");
  expectNothingExtracted(analysis);
});
