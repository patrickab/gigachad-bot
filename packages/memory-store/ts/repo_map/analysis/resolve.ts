/** Resolves a file's extracted imports to files of the repository and builds its analysis. */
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
  const submoduleSpecifier = unit.resolution?.submoduleSpecifier;
  const extractedImports =
    submoduleSpecifier === undefined
      ? extraction.imports
      : extraction.imports.flatMap((extracted) => withSubmodulesSplit(extracted, submoduleSpecifier, candidatesOf, context.files));
  const resolvedImports = extractedImports
    .map((extracted) => ({ extracted, record: importRecord(extracted, path, firstExisting(candidatesOf(extracted.specifier), context.files)) }))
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

/** Splits each imported name that is itself a module of `files` into a whole-module import of its own. */
function withSubmodulesSplit(
  extracted: ExtractedImport,
  submoduleSpecifier: (specifier: string, name: string) => string,
  candidatesOf: (specifier: string) => Iterable<string>,
  files: ReadonlySet<string>,
): ExtractedImport[] {
  const submoduleImports: ExtractedImport[] = [];
  const remainingNames = extracted.names.filter(({ name, local, line }) => {
    const specifier = submoduleSpecifier(extracted.specifier, name);
    const isModule = firstExisting(candidatesOf(specifier), files) !== null;
    if (!isModule) return true;
    const handedOn = extracted.handedOn.some((handed) => handed.name === name && handed.exportedName === local);
    submoduleImports.push({
      specifier,
      line: extracted.line,
      names: [],
      binding: null,
      handsOn: extracted.handsOn,
      isTypeOnly: extracted.isTypeOnly,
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

function importRecord(extracted: ExtractedImport, path: string, target: string | null): ImportRecord {
  const record: ImportRecord = {
    specifier: extracted.specifier,
    line: extracted.line,
    resolved: target === null || target === path ? [] : [target],
    names: extracted.names.map(({ name, local }) => ({ name, local })),
    wholeModule: extracted.names.length === 0 || extracted.binding !== null,
  };
  if (extracted.memberUses !== undefined) record.memberUses = extracted.memberUses;
  if (extracted.isTypeOnly) record.isTypeOnly = true;
  return record;
}

function firstExisting(candidates: Iterable<string>, files: ReadonlySet<string>): string | null {
  for (const candidate of candidates) if (files.has(candidate)) return candidate;
  return null;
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
