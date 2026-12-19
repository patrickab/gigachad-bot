/**
 * The source analysis of repo-map (contract repo-map-source-analysis): language support, imports resolved to files,
 * top-level definitions and the parse outcome per file. Internal: not exported from the package entry.
 *
 * - Importing this module loads no WebAssembly; a grammar loads at the first file of its language (./grammars.ts)
 * - Two steps per file: ./extract.ts (text + unit) and ./resolve.ts (extraction + path + context)
 * - Never rejects for file content; rejects with RepoMapError "grammar_unavailable" for an install defect
 * - Extractions come from the parse cache under `storeDirectory` when it holds them (./cache.ts): a file answered from
 *   it is not parsed, so a call answered wholly from the cache loads no WebAssembly
 * - Each new extraction is written to the cache as soon as it is parsed: a call killed part-way keeps what it parsed
 */
import { openExtractionCache, type ExtractionCache } from "./cache.ts";
import { extract } from "./extract.ts";
import { unitFor } from "./languages/index.ts";
import { resolveExtraction, supportOf } from "./resolve.ts";
import type { AnalysisContext, AnalysisInput, FileAnalysis, LanguageSupport } from "./types.ts";

export type * from "./types.ts";

export function languageOf(path: string): LanguageSupport {
  return supportOf(unitFor(path));
}

export { configPathsFor } from "./resolve.ts";

export async function analyseFiles(inputs: readonly AnalysisInput[], context: AnalysisContext): Promise<Map<string, FileAnalysis>> {
  const cache = openExtractionCache(context.storeDirectory);
  const analyses = new Map<string, FileAnalysis>();
  for (const input of inputs) analyses.set(input.path, await analyseFile(input, context, cache));
  return analyses;
}

async function analyseFile({ path, content }: AnalysisInput, context: AnalysisContext, cache: ExtractionCache): Promise<FileAnalysis> {
  const unit = unitFor(path);
  if (unit === null) {
    return { path, support: supportOf(null), outcome: "no-grammar", imports: [], definitions: [], reExports: [], nameUses: [] };
  }
  const extraction = cache.get(content, unit) ?? cache.put(content, unit, await extract(content, unit));
  return resolveExtraction(path, unit, extraction, context);
}
