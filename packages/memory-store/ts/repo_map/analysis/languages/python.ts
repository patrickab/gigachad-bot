/**
 * The language unit for Python.
 *
 * - Exported: names not starting with `_` or listed in `__all__`; imported names only when listed
 * - Absolute imports resolve from the repository root, each directory above the file and their `src` directories
 */
import { posix } from "node:path";
import { directoriesAbove, type ImportResolution, type LanguageUnit } from "./unit.ts";
import type { InterfaceKind } from "../../notes/types.ts";

const VERSION = 4;
const MODULE_FILE_EXTENSION = ".py";
const PACKAGE_FILE_NAME = "__init__.py";
const SOURCE_DIRECTORY_NAME = "src";
const PRIVATE_PREFIX = "_";

const BODY_WITH_DOCSTRING = `":" @definition.body body: (block . (expression_statement (string) @definition.documentation)?)`;
const FUNCTION = `(function_definition name: (identifier) @definition.name ${BODY_WITH_DOCSTRING}) @definition`;
const CLASS = `(class_definition name: (identifier) @definition.name ${BODY_WITH_DOCSTRING}) @definition`;

// Every top-level binding is offered, since Python can import any; `isExported` decides `exported`
const DEFINITIONS_QUERY = `
((module [${FUNCTION} (decorated_definition definition: ${FUNCTION})])
  (#set! definition.kind "function") (#set! definition.exported "true"))
((module [${CLASS} (decorated_definition definition: ${CLASS})])
  (#set! definition.kind "class") (#set! definition.exported "true"))
((module (expression_statement (assignment left: (identifier) @definition.name "="? @definition.body) @definition))
  (#set! definition.kind "constant") (#set! definition.exported "true"))
((module (import_from_statement name: [(dotted_name) @definition.name (aliased_import alias: (identifier) @definition.name)]) @definition)
  (#set! definition.kind "re-export") (#set! definition.exported "true"))
((module (import_statement name: (aliased_import alias: (identifier) @definition.name)) @definition)
  (#set! definition.kind "re-export") (#set! definition.exported "true"))
`;

const IMPORTS_QUERY = `
(import_statement name: (dotted_name) @import.source @import)
(import_statement name: (aliased_import name: (dotted_name) @import.source alias: (identifier) @import.binding) @import)
((import_from_statement module_name: (_) @import.source) @import (#set! import.handsOnBindings "true"))
((import_from_statement module_name: (_) @import.source
   name: [(dotted_name) @import.name (aliased_import name: (dotted_name) @import.name alias: (identifier) @import.alias)]) @import
  (#set! import.handsOnBindings "true"))
`;

const LISTED_EXPORTS_QUERY = `
((module (expression_statement (assignment left: (identifier) @_name
   right: [(list (string (string_content) @export.listed)) (tuple (string (string_content) @export.listed))])))
  (#eq? @_name "__all__"))
`;

const LOCALS_QUERY = `
[(function_definition) (lambda) (class_definition) (list_comprehension) (set_comprehension) (dictionary_comprehension)
 (generator_expression)] @local.scope
(parameters (identifier) @local.definition)
(lambda_parameters (identifier) @local.definition)
(typed_parameter (identifier) @local.definition)
(default_parameter name: (identifier) @local.definition)
(typed_default_parameter name: (identifier) @local.definition)
(list_splat_pattern (identifier) @local.definition)
(dictionary_splat_pattern (identifier) @local.definition)
(assignment left: (identifier) @local.definition)
(assignment left: (pattern_list (identifier) @local.definition))
(augmented_assignment left: (identifier) @local.definition)
(for_statement left: (identifier) @local.definition)
(for_statement left: (pattern_list (identifier) @local.definition))
(for_in_clause left: (identifier) @local.definition)
(for_in_clause left: (pattern_list (identifier) @local.definition))
(as_pattern_target (identifier) @local.definition)
(identifier) @local.reference
(attribute attribute: (identifier) @local.ignore)
(keyword_argument name: (identifier) @local.ignore)
[(import_statement) (import_from_statement) (future_import_statement)] @local.ignore
`;

const STRING_OPENING = /^([a-zA-Z]*)("""|'''|"|')/;
const NON_DOCSTRING_PREFIX = /[fb]/i;

function documentation(texts: readonly string[]): string {
  const docstring = texts.at(-1);
  if (docstring === undefined) return "";
  const opening = STRING_OPENING.exec(docstring);
  if (opening === null) return "";
  const [, prefix = "", quote = ""] = opening;
  if (NON_DOCSTRING_PREFIX.test(prefix)) return "";
  const isClosed = docstring.endsWith(quote) && docstring.length >= docstring.indexOf(quote) + 2 * quote.length;
  const textStart = docstring.indexOf(quote) + quote.length;
  const textEnd = isClosed ? docstring.length - quote.length : docstring.length;
  const [firstLine = "", ...otherLines] = docstring.slice(textStart, textEnd).split("\n");
  return [firstLine.trim(), ...dedentedLines(otherLines)].join("\n").replace(/^\n+|\n+$/g, "");
}

function dedentedLines(lines: readonly string[]): string[] {
  const trimmedLines = lines.map((line) => line.trimEnd());
  const indentations = trimmedLines.filter((line) => line !== "").map((line) => line.length - line.trimStart().length);
  const commonIndentation = Math.min(...indentations);
  return trimmedLines.map((line) => line.slice(commonIndentation));
}

function isExported(name: string, listedNames: ReadonlySet<string>, kind: InterfaceKind): boolean {
  if (listedNames.has(name)) return true;
  return kind !== "re-export" && !name.startsWith(PRIVATE_PREFIX);
}

function* moduleCandidatesAt(base: string, moduleSegments: readonly string[]): Generator<string> {
  if (base === ".." || base.startsWith("../")) return;
  const modulePath = posix.join(base, ...moduleSegments);
  if (moduleSegments.length > 0) yield modulePath + MODULE_FILE_EXTENSION;
  yield posix.join(modulePath, PACKAGE_FILE_NAME);
}

/** `..a.b` -> two dots, segments a, b. */
function* moduleCandidates(importingPath: string, specifier: string): Generator<string> {
  const dotCount = /^\.*/.exec(specifier)![0].length;
  const moduleName = specifier.slice(dotCount);
  const moduleSegments = moduleName === "" ? [] : moduleName.split(".");
  if (dotCount > 0) {
    const parentSteps = Array<string>(dotCount - 1).fill("..");
    yield* moduleCandidatesAt(posix.join(posix.dirname(importingPath), ...parentSteps), moduleSegments);
    return;
  }
  const directories = directoriesAbove(importingPath);
  const sourceDirectories = directories.map((directory) => posix.join(directory, SOURCE_DIRECTORY_NAME)).reverse();
  const bases = new Set([...directories, ...sourceDirectories]);
  for (const base of bases) yield* moduleCandidatesAt(base, moduleSegments);
}

const resolution: ImportResolution = {
  resolverFor: (importingPath) => (specifier) => moduleCandidates(importingPath, specifier),
  submoduleSpecifier: (specifier, name) => (specifier.endsWith(".") ? specifier + name : `${specifier}.${name}`),
};

export const pythonUnit: LanguageUnit = {
  id: "python",
  extensions: [MODULE_FILE_EXTENSION],
  grammar: "python",
  codeFence: "python",
  version: VERSION,
  queries: { definitions: DEFINITIONS_QUERY, imports: IMPORTS_QUERY, listedExports: LISTED_EXPORTS_QUERY, locals: LOCALS_QUERY },
  documentation,
  isExported,
  resolution,
};
