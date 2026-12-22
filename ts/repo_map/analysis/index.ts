/**
 * The source analysis of repo-map (contract repo-map-source-analysis): language support, imports resolved to files,
 * top-level definitions and the parse outcome per file. Internal: not exported from the package entry.
 *
 * - Importing this module loads no WebAssembly; a grammar loads at the first file of its language (./grammars.ts)
 * - Two steps per file: ./extract.ts (text + unit) and ./resolve.ts (extraction + path + context)
 * - Never rejects for file content; rejects with RepoMapError "grammar_unavailable" for an install defect
 * - Extractions come from the parse cache under `storeDirectory` when it holds them (./cache.ts): a file answered from
 *   it is not parsed, so a call answered wholly from the cache loads no WebAssembly
 * - The files the cache lacks are extracted on worker threads or the calling thread (./pool.ts, setting
 *   `REPO_MAP_PARSE_WORKERS`), each written to the cache as its result is back; resolution runs on the calling thread
 * - The answer's entries are in input order, whichever thread extracted what
 */
import { openExtractionCache } from "./cache.ts";
import { unitFor } from "./languages/index.ts";
import { extractAll, type ExtractionRequest } from "./pool.ts";
import { resolveExtraction, supportOf } from "./resolve.ts";
import type { AnalysisContext, AnalysisInput, FileAnalysis, LanguageSupport } from "./types.ts";

export type * from "./types.ts";

export function languageOf(path: string): LanguageSupport {
  return supportOf(unitFor(path));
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
  return { path, support: supportOf(null), outcome: "no-grammar", imports: [], definitions: [], reExports: [], nameUses: [] };
}
