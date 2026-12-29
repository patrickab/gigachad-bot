/** Analyses one file's content for the language tests and reads edges, uses and definitions off the result. */
import { analyseFiles, type Definition, type FileAnalysis } from "../index.ts";

export const NO_CONFIGS = new Map<string, string>();

export async function analyse(path: string, content: string, files: string[] = [], configs = NO_CONFIGS): Promise<FileAnalysis> {
  const context = { files: new Set([path, ...files]), configs, storeDirectory: null };
  const analyses = await analyseFiles([{ path, content }], context);
  return analyses.get(path)!;
}

export async function edgesOf(path: string, content: string, files: string[], configs = NO_CONFIGS): Promise<string[]> {
  const analysis = await analyse(path, content, files, configs);
  return [...new Set(analysis.imports.flatMap((record) => record.resolved))].sort();
}

/** The names taken from each imported file. */
export async function usesOf(path: string, content: string, files: string[]): Promise<{ path: string; names: string[] }[]> {
  const analysis = await analyse(path, content, files);
  const namesByPath = new Map<string, string[]>();
  for (const record of analysis.imports) {
    for (const resolvedPath of record.resolved) {
      const names = [...(namesByPath.get(resolvedPath) ?? []), ...record.names.map(({ name }) => name)];
      namesByPath.set(resolvedPath, [...new Set(names)].sort());
    }
  }
  return [...namesByPath].map(([resolvedPath, names]) => ({ path: resolvedPath, names })).sort((a, b) => a.path.localeCompare(b.path));
}

export function definitionIn(analysis: FileAnalysis, name: string): Pick<Definition, "kind" | "signature" | "documentation"> & { line: number | null } {
  const definition = analysis.definitions.find((candidate) => candidate.name === name);
  if (definition === undefined) return { kind: "unknown", line: null, signature: "", documentation: "" };
  return { kind: definition.kind, line: definition.startLine, signature: definition.signature, documentation: definition.documentation };
}
