/**
 * Analyses source files: language support, imports resolved to files, top-level definitions and the parse outcome.
 *
 * File content never makes it reject; a grammar that cannot load does, with RepoMapError "grammar_unavailable".
 */
import { openExtractionCache } from "./cache.ts";
import { unitFor } from "./languages/index.ts";
import { extractAll, type ExtractionRequest } from "./pool.ts";
import { resolveExtraction } from "./resolve.ts";
import type { AnalysisContext, AnalysisInput, FileAnalysis, LanguageSupport } from "./types.ts";

export type * from "./types.ts";

export function languageOf(path: string): LanguageSupport {
  const unit = unitFor(path);
  if (unit === null) return { language: null, grammar: false };
  return { language: unit.id, grammar: true, codeFence: unit.codeFence };
}

export { configPathsFor } from "./resolve.ts";

export async function analyseFiles(inputs: readonly AnalysisInput[], context: AnalysisContext): Promise<Map<string, FileAnalysis>> {
  const requests: ExtractionRequest[] = [];
  for (const { path, content } of inputs) {
    const unit = unitFor(path);
    if (unit !== null) requests.push({ path, content, unit });
  }
  const extractions = await extractAll(requests, openExtractionCache(context.storeDirectory));

  const analyses = new Map<string, FileAnalysis>();
  for (const { path } of inputs) {
    const unit = unitFor(path);
    analyses.set(path, unit === null ? analysisWithoutGrammar(path) : resolveExtraction(path, unit, extractions.get(path)!, context));
  }
  return analyses;
}

function analysisWithoutGrammar(path: string): FileAnalysis {
  return { path, outcome: "no-grammar", imports: [], definitions: [], reExports: [], nameUses: [] };
}
