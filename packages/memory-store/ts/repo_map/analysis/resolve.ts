/**
 * Resolution: extraction + path + context -> FileAnalysis. Runs on every call; reads nothing but its arguments.
 *
 * - A unit without `resolution` gives imports with no candidates, so no edges, no re-exports and no name uses
 * - An import resolves to the first candidate that is in `files`; the importing file is left out, so a candidate
 *   giving only it resolves to none
 * - `memberUses` is passed on as extracted (present exactly when the unit tracks the statement's members)
 * - A config missing from `context.configs` is an absent config (the unit's resolver reads only what it gets)
 * - Re-exports and name uses come from imports resolving to exactly one file candidate; hand-on statements give no name uses
 * - With the unit's `submoduleSpecifier`, a name whose module exists in `files` (the importing file included) leaves its
 *   statement for a record of its own taking that module whole at the statement's line; a statement left without
 *   names it had gives no record
 * - Definitions: sorted by start line then name; the first definition of a name in file order decides
 */
import type { Extraction, ExtractedImport } from "./extract.ts";
import { unitFor } from "./languages/index.ts";
import type { LanguageUnit } from "./languages/unit.ts";
import type { AnalysisContext, Definition, FileAnalysis, ImportRecord, LanguageSupport, NameUse, ReExport } from "./types.ts";

export function supportOf(unit: LanguageUnit | null): LanguageSupport {
  if (unit === null) return { language: null, grammar: false, importResolution: false };
  return { language: unit.id, grammar: true, importResolution: unit.resolution !== undefined, codeFence: unit.codeFence };
}

/** The config files whose content the import resolution of `path` needs. */
export function configPathsFor(path: string, files: ReadonlySet<string>): string[] {
  return unitFor(path)?.resolution?.configPaths?.(path, files) ?? [];
}

export function resolveExtraction(path: string, unit: LanguageUnit, extraction: Extraction, context: AnalysisContext): FileAnalysis {
  const candidatesOf = unit.resolution?.resolverFor(path, context.files, context.configs) ?? (() => []);
  const filesOf = candidateFiles(context.files);
  const submoduleSpecifier = unit.resolution?.submoduleSpecifier;
  const extractedImports =
    submoduleSpecifier === undefined
      ? extraction.imports
      : extraction.imports.flatMap((extracted) => withSubmodulesSplit(extracted, submoduleSpecifier, candidatesOf, context.files));
  const resolvedImports = extractedImports
    .map((extracted) => ({ extracted, record: importRecord(extracted, path, candidatesOf(extracted.specifier), filesOf) }))
    .sort((a, b) => a.record.line - b.record.line);
  const singleFileImports = resolvedImports.filter(({ record }) => record.resolved.length === 1);
  return {
    path,
    support: supportOf(unit),
    outcome: extraction.outcome,
    imports: resolvedImports.map(({ record }) => record),
    definitions: firstDefinitionPerName(extraction.definitions),
    reExports: singleFileImports.flatMap(({ extracted, record }) => reExportsOf(extracted, record.resolved[0]!)).sort((a, b) => a.line - b.line),
    nameUses: singleFileImports.flatMap(({ extracted, record }) => nameUsesOf(extracted, record.resolved[0]!)),
  };
}

/** The statement without the names that are modules of `files`, plus one whole-module import per such name. */
function withSubmodulesSplit(
  extracted: ExtractedImport,
  submoduleSpecifier: (specifier: string, name: string) => string,
  candidatesOf: (specifier: string) => string[],
  files: ReadonlySet<string>,
): ExtractedImport[] {
  const submoduleImports: ExtractedImport[] = [];
  const remainingNames = extracted.names.filter(({ name, local, line }) => {
    const specifier = submoduleSpecifier(extracted.specifier, name);
    const isModule = candidatesOf(specifier).some((candidate) => files.has(candidate));
    if (!isModule) return true;
    const handedOn = extracted.handedOn.some((handed) => handed.name === name && handed.exportedName === local);
    submoduleImports.push({
      specifier,
      line: extracted.line,
      names: [],
      binding: null,
      handsOn: extracted.handsOn,
      handedOn: handedOn ? [{ name: null, exportedName: local, line }] : [],
    });
    return false;
  });
  if (submoduleImports.length === 0) return [extracted];
  const remainingHandedOn = extracted.handedOn.filter((handed) =>
    remainingNames.some(({ name, local }) => handed.name === name && handed.exportedName === local),
  );
  const remainingImport = { ...extracted, names: remainingNames, handedOn: remainingHandedOn };
  return remainingNames.length === 0 ? submoduleImports : [remainingImport, ...submoduleImports];
}

function importRecord(
  extracted: ExtractedImport,
  path: string,
  candidates: string[],
  filesOf: (candidate: string) => readonly string[],
): ImportRecord {
  const firstFiles = candidates.map(filesOf).find((files) => files.length > 0) ?? [];
  const record: ImportRecord = {
    specifier: extracted.specifier,
    line: extracted.line,
    candidates,
    resolved: firstFiles.filter((file) => file !== path),
    names: extracted.names.map(({ name, local }) => ({ name, local })),
    wholeModule: extracted.names.length === 0 || extracted.binding !== null,
  };
  if (extracted.memberUses !== undefined) record.memberUses = extracted.memberUses;
  return record;
}

/** Candidate -> the files of `files` it gives: itself when present. */
function candidateFiles(files: ReadonlySet<string>): (candidate: string) => readonly string[] {
  return (candidate) => (files.has(candidate) ? [candidate] : []);
}

function reExportsOf(extracted: ExtractedImport, resolvedPath: string): ReExport[] {
  return extracted.handedOn.map(({ name, exportedName, line }) => ({ path: resolvedPath, name, exportedName, line }));
}

function nameUsesOf(extracted: ExtractedImport, resolvedPath: string): NameUse[] {
  if (extracted.handsOn) return [];
  return extracted.names.map(({ name, useCount }) => ({ path: resolvedPath, name, useCount }));
}

function firstDefinitionPerName(definitions: readonly Definition[]): Definition[] {
  const firstByName = new Map<string, Definition>();
  for (const definition of definitions) if (!firstByName.has(definition.name)) firstByName.set(definition.name, definition);
  return [...firstByName.values()].sort((a, b) => a.startLine - b.startLine || a.name.localeCompare(b.name));
}
