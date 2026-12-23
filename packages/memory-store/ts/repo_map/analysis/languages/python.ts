/**
 * The unit python (.py).
 *
 * - Exported: a top-level name not starting with `_`, or listed in `__all__` (a list or tuple of string literals); a
 *   name a from-import or `import m as a` binds (kind "re-export") only when `__all__` lists it. Every top-level
 *   binding is offered to other files whatever the rule says, since Python can import any of them
 * - Kinds: `def` and `async def` -> "function"; `class` -> "class"; an assignment or annotation to a plain name ->
 *   "constant"; the names a top-level from-import binds and the alias of `import m as a` -> "re-export"
 *   (`from __future__` binds nothing; `import a.b` and a star bind no name of their own)
 * - Import forms: `import a.b`, `import a as b` (one record per module of a comma list), `from m import a, b as c`,
 *   parenthesised lists, `from m import *`, relative `from . import a`, `from ..m import a`; imports inside functions
 *   and blocks count as well. A from-import hands on what it binds, so its names are both used and re-exported
 * - An imported name may itself be a module: `from pkg import a` takes pkg/a.py whole when it exists, else the name `a`
 *   of pkg (`submoduleSpecifier`)
 * - Resolution: `a.b` names a/b.py, else a/b/__init__.py; absolute modules from the repository root first, then each
 *   directory down to the importing file's own, then the `src` directory beside each of these, the nearest first (a src
 *   layout puts `src` on the path, so tests/ imports src/lib/x.py as `lib.x`); one leading dot is the importing file's
 *   directory, each further dot one directory up; nothing outside the repository
 * - Documentation: the docstring opening the body (string prefix and quotes stripped, first line trimmed, the others
 *   dedented); constants and re-exports have none
 * - Uses: identifiers outside import statements, not after a member dot, not a keyword argument's name; a parameter,
 *   assignment, loop or `as` target of a function, lambda, class or comprehension shadows the name inside it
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

/** Every top-level binding is offered (`definition.exported`); `isExported` decides the `exported` field. */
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

/** A plain import gives one record per module of its list, so `@import` is the list entry. */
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

/** The docstring's text: prefix and quotes stripped, first line trimmed, the others dedented, outer blank lines dropped. */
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

/** The lines with line ends trimmed and the indentation common to the non-empty ones removed. */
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

/** The files a module may be at below `base`: `a/b.py`, then `a/b/__init__.py`; none outside the repository. */
function moduleCandidatesAt(base: string, moduleSegments: readonly string[]): string[] {
  if (base === ".." || base.startsWith("../")) return [];
  const modulePath = posix.join(base, ...moduleSegments);
  const packageFile = posix.join(modulePath, PACKAGE_FILE_NAME);
  return moduleSegments.length === 0 ? [packageFile] : [modulePath + MODULE_FILE_EXTENSION, packageFile];
}

/** `..a.b` -> two dots, segments a, b. */
function moduleCandidates(importingPath: string, specifier: string): string[] {
  const dotCount = /^\.*/.exec(specifier)![0].length;
  const moduleName = specifier.slice(dotCount);
  const moduleSegments = moduleName === "" ? [] : moduleName.split(".");
  if (dotCount > 0) {
    const parentSteps = Array<string>(dotCount - 1).fill("..");
    return moduleCandidatesAt(posix.join(posix.dirname(importingPath), ...parentSteps), moduleSegments);
  }
  const directories = directoriesAbove(importingPath);
  const sourceDirectories = directories.map((directory) => posix.join(directory, SOURCE_DIRECTORY_NAME)).reverse();
  const bases = new Set([...directories, ...sourceDirectories]);
  return [...bases].flatMap((base) => moduleCandidatesAt(base, moduleSegments));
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
