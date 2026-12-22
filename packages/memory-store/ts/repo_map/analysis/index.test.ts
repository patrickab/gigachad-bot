/**
 * Tests of the analysis entry: language support per path, grammar loading, query compilation and the outcomes
 * of files without a grammar or with syntax errors. Language-specific extraction is tested by the fixture suites.
 */
import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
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

test.each([".go", ".php", ".kt", ".swift", ".c", ".java", ".rb", ".sh"])("a %s file is of unknown language", async (extension) => {
  const analysis = await analyse(`src/main${extension}`, "x\n");
  expect(analysis.support).toEqual({ language: null, grammar: false, importResolution: false });
  expect(analysis.outcome).toBe("no-grammar");
  expectNothingExtracted(analysis);
});

test("the registry holds exactly the six units", () => {
  expect(LANGUAGE_UNITS.map((unit) => unit.id)).toEqual(["typescript", "tsx", "javascript", "jsx", "python", "rust"]);
});

test("text with a syntax error never rejects and has outcome errors", async () => {
  const content = readFileSync(new URL("./languages/fixtures/typescript/syntax-error.ts", import.meta.url), "utf8");
  const analysis = await analyse("src/broken.ts", content);
  expect(analysis.outcome).toBe("errors");
});
