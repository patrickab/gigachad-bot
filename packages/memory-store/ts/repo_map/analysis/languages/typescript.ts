/**
 * The units typescript (.ts .mts .cts), tsx (.tsx), javascript (.js .mjs .cjs) and jsx (.jsx): one set of queries,
 * written per grammar dialect, since the javascript grammar lacks the TypeScript-only node types.
 *
 * - Exported: a declaration of an export statement, or a top-level declaration named by a local export list
 * - Kinds: functions (async, generator, declare) -> "function"; classes (abstract, declare) -> "class";
 *   `const`/`let`/`var` declarators -> "constant"; interfaces -> "interface"; type aliases, enums -> "type"; namespaces, modules and
 *   `import x =` aliases -> "unknown"; `export default function|class` -> name "default" of that kind, any other
 *   default -> "unknown"; `export { a } from`, `export * as ns from` -> "re-export"
 * - Import forms: default, named (aliases, inline `type`), namespace, side effect, `import x = require()`,
 *   `export ... from`, `export * from`, dynamic `import("x")` and `require("x")` with a string literal
 * - Two valid TypeScript forms the grammar cannot read are parsed as stand-ins of the same length (`parseableText`)
 * - Resolution: relative specifiers, else the `compilerOptions.paths` of the nearest tsconfig.json (before a
 *   jsconfig.json of the same directory); a config that is missing or does not parse gives no alias
 * - A specifier ending in `.`, `..` or `/` names a directory, so only its index file, never a file of the directory's name
 * - Documentation: a JSDoc block (`/**`) directly above, else the run of `//` lines directly above
 */
import { posix } from "node:path";
import type { ImportResolution, LanguageUnit, UnitQueries } from "./unit.ts";

const SCRIPT_EXTENSIONS = [".ts", ".tsx", ".mts", ".cts", ".d.ts", ".js", ".jsx", ".mjs", ".cjs"];
/** A JavaScript extension and the TypeScript extensions its source may have. */
const TYPESCRIPT_COUNTERPARTS: Record<string, string[]> = {
  ".js": [".ts", ".tsx"],
  ".jsx": [".tsx"],
  ".mjs": [".mts"],
  ".cjs": [".cts"],
};
const CONFIG_FILE_NAMES = ["tsconfig.json", "jsconfig.json"];
const VERSION = 4;

type Dialect = "typescript" | "javascript";

const STRING = `(string (string_fragment) @import.source)`;

/** A name in an import or export list; the javascript grammar gives `default` there as an unnamed token. */
const LISTED_NAME = `[(_) "default"]`;

/** `<typeof import(`: `import` as the first type argument of a call. */
const IMPORT_AS_FIRST_TYPE_ARGUMENT = /(<\s*typeof\s+)import(?=\s*\()/g;
/** `export type * from`. */
const TYPE_ONLY_STAR_EXPORT = /(\bexport\s+)type(?=\s*\*\s*from\b)/g;
/** An identifier as long as `import`; its node still gives the text `import`, by which the imports query finds it. */
const IMPORT_STAND_IN = "_mport";
const BLANKED_TYPE = " ".repeat("type".length);

/**
 * `content` with the two valid forms tree-sitter-typescript 0.23.2 cannot read replaced by equally long ones it can.
 *
 * - Remove it, and the `import` identifier in the imports query, once a release holds the fixes of these pull requests of
 *   https://github.com/tree-sitter/tree-sitter-typescript: 383, 385 or 375 (`typeof import`), 358 or 360 (`export type *`)
 * - Not covered: an import type without `typeof` as first type argument (`f<import("x").B>()`, read by 383) leaves the file with `errors`
 * - A match in a string, template, comment or regular expression changes no token and gives no import: only the parser
 *   sees the replacement
 */
function parseableText(content: string): string {
  return content.replace(IMPORT_AS_FIRST_TYPE_ARGUMENT, `$1${IMPORT_STAND_IN}`).replace(TYPE_ONLY_STAR_EXPORT, `$1${BLANKED_TYPE}`);
}

/** Declarations by kind: each a node pattern capturing @definition.name and @definition.body. */
function declarations(dialect: Dialect): [kind: string, pattern: string][] {
  const className = dialect === "typescript" ? "type_identifier" : "identifier";
  const shared: [string, string][] = [
    ["function", `[(function_declaration name: (identifier) @definition.name body: (_) @definition.body)
                   (generator_function_declaration name: (identifier) @definition.name body: (_) @definition.body)]`],
    ["class", `(class_declaration name: (${className}) @definition.name body: (_) @definition.body)`],
    ["constant", `[(lexical_declaration (variable_declarator name: (identifier) @definition.name "="? @definition.body))
                   (variable_declaration (variable_declarator name: (identifier) @definition.name "="? @definition.body))]`],
  ];
  if (dialect === "javascript") return shared;
  return [
    ...shared,
    ["function", `[(function_signature name: (identifier) @definition.name)
                   (ambient_declaration (function_signature name: (identifier) @definition.name))]`],
    ["class", `[(abstract_class_declaration name: (type_identifier) @definition.name body: (_) @definition.body)
                (ambient_declaration (class_declaration name: (type_identifier) @definition.name body: (_) @definition.body))]`],
    ["constant", `(ambient_declaration (lexical_declaration (variable_declarator name: (identifier) @definition.name)))`],
    ["interface", `(interface_declaration name: (type_identifier) @definition.name body: (_) @definition.body)`],
    ["type", `[(type_alias_declaration name: (type_identifier) @definition.name "=" @definition.body)
               (enum_declaration name: (identifier) @definition.name body: (_) @definition.body)]`],
    ["unknown", `[(internal_module name: (identifier) @definition.name)
                  (module name: (identifier) @definition.name)
                  (ambient_declaration [(internal_module name: (identifier) @definition.name) (module name: (identifier) @definition.name)])
                  (import_alias . (identifier) @definition.name)]`],
  ];
}

function definitionsQuery(dialect: Dialect): string {
  const exported = declarations(dialect).map(
    ([kind, pattern]) => `((program (export_statement "export" @definition.start declaration: ${pattern}) @definition)
  (#not-match? @definition "^export\\\\s+default") (#set! definition.kind "${kind}") (#set! definition.exported "true"))`,
  );
  const local = declarations(dialect).map(([kind, pattern]) => `((program ${pattern} @definition) (#set! definition.kind "${kind}"))`);
  return `
${exported.join("\n")}
${local.join("\n")}
((export_statement "default" declaration: [(function_declaration body: (_) @definition.body)
                                            (generator_function_declaration body: (_) @definition.body)]) @definition
  (#set! definition.name "default") (#set! definition.kind "function") (#set! definition.exported "true"))
((export_statement "default" value: [(function_expression body: (_) @definition.body)
                                      (generator_function body: (_) @definition.body)]) @definition
  (#set! definition.name "default") (#set! definition.kind "function") (#set! definition.exported "true"))
((export_statement "default" [declaration: (class_declaration body: (_) @definition.body)
                              value: (class body: (_) @definition.body)]) @definition
  (#set! definition.name "default") (#set! definition.kind "class") (#set! definition.exported "true"))
((export_statement "default" value: (_) @_value) @definition
  (#not-match? @_value "^(async\\\\s+)?(function|class)")
  (#set! definition.name "default") (#set! definition.kind "unknown") (#set! definition.exported "true"))
((export_statement (export_clause (export_specifier name: ${LISTED_NAME} @definition.name alias: ${LISTED_NAME}? @definition.alias)) source: (_)) @definition
  (#set! definition.kind "re-export") (#set! definition.exported "true"))
((export_statement (namespace_export ${LISTED_NAME} @definition.name) source: (_)) @definition
  (#set! definition.kind "re-export") (#set! definition.exported "true"))
`;
}

function importsQuery(dialect: Dialect): string {
  const typescriptOnly = `
(import_statement (import_require_clause (identifier) @import.binding source: ${STRING})) @import
((call_expression function: (identifier) @_function arguments: (arguments . ${STRING})) @import (#eq? @_function "import"))`;
  return `
(import_statement source: ${STRING}) @import
((import_statement (import_clause (identifier) @import.alias) source: ${STRING}) @import (#set! import.name "default"))
(import_statement (import_clause (named_imports (import_specifier name: ${LISTED_NAME} @import.name alias: (_)? @import.alias))) source: ${STRING}) @import
(import_statement (import_clause (namespace_import (identifier) @import.binding)) source: ${STRING}) @import
((export_statement source: ${STRING}) @import (#set! import.handsOn "true"))
((export_statement (export_clause (export_specifier name: ${LISTED_NAME} @import.name alias: ${LISTED_NAME}? @import.alias)) source: ${STRING}) @import
  (#set! import.handsOn "true"))
((export_statement (namespace_export ${LISTED_NAME} @import.binding) source: ${STRING}) @import (#set! import.handsOn "true"))
(call_expression function: (import) arguments: (arguments . ${STRING})) @import
((call_expression function: (identifier) @_function arguments: (arguments . ${STRING})) @import (#eq? @_function "require"))
${dialect === "typescript" ? typescriptOnly : ""}
`;
}

const LOCAL_EXPORTS_QUERY = `
(export_statement (export_clause (export_specifier name: ${LISTED_NAME} @export.local alias: ${LISTED_NAME}? @export.name)) !source) @export
`;

function localsQuery(dialect: Dialect): string {
  const parameters =
    dialect === "typescript"
      ? `(required_parameter pattern: (identifier) @local.definition)
         (optional_parameter pattern: (identifier) @local.definition)
         (type_identifier) @local.reference`
      : `(formal_parameters (identifier) @local.definition)`;
  return `
[(statement_block) (function_declaration) (generator_function_declaration) (function_expression) (generator_function)
 (arrow_function) (method_definition) (for_statement) (for_in_statement) (catch_clause) (class_body)] @local.scope
(variable_declarator name: (identifier) @local.definition)
(shorthand_property_identifier_pattern) @local.definition
(pair_pattern value: (identifier) @local.definition)
(array_pattern (identifier) @local.definition)
(rest_pattern (identifier) @local.definition)
(assignment_pattern left: (identifier) @local.definition)
(arrow_function parameter: (identifier) @local.definition)
(catch_clause parameter: (identifier) @local.definition)
(for_in_statement ["const" "let" "var"] left: (identifier) @local.definition)
(function_declaration name: (identifier) @local.definition)
${parameters}
(identifier) @local.reference
(shorthand_property_identifier) @local.reference
[(import_statement) (export_clause)] @local.ignore
`;
}

function queriesOf(dialect: Dialect): UnitQueries {
  return {
    definitions: definitionsQuery(dialect),
    imports: importsQuery(dialect),
    localExports: LOCAL_EXPORTS_QUERY,
    locals: localsQuery(dialect),
    comments: "(comment) @comment",
  };
}

/** A JSDoc block directly above, else the trailing run of `//` comments; markers stripped, common indentation removed. */
function documentation(commentTexts: readonly string[]): string {
  const lastComment = commentTexts.at(-1);
  if (lastComment === undefined) return "";
  if (lastComment.startsWith("/**")) {
    const lines = lastComment
      .split("\n")
      .map((line) => line.trimStart().replace(/^\/\*\* ?/, "").replace(/\*\/\s*$/, "").replace(/^\s*\* ?/, ""));
    return dedentedText(lines);
  }
  const lineComments: string[] = [];
  for (const text of [...commentTexts].reverse()) {
    if (!text.startsWith("//")) break;
    lineComments.unshift(text.replace(/^\/\/ ?/, ""));
  }
  return dedentedText(lineComments);
}

/** The lines without trailing spaces, without the indentation all non-blank lines share, without leading and trailing blank lines. */
function dedentedText(lines: readonly string[]): string {
  const trimmedLines = lines.map((line) => line.trimEnd());
  const indentations = trimmedLines.filter((line) => line !== "").map((line) => line.length - line.trimStart().length);
  const commonIndentation = Math.min(...indentations);
  return trimmedLines
    .map((line) => line.slice(commonIndentation))
    .join("\n")
    .replace(/^\n+|\n+$/g, "");
}

/** The nearest config file of `importingPath`: a tsconfig.json before a jsconfig.json of the same directory. */
function configPaths(importingPath: string, files: ReadonlySet<string>): string[] {
  for (let directory = posix.dirname(importingPath); ; directory = posix.dirname(directory)) {
    for (const name of CONFIG_FILE_NAMES) {
      const configPath = directory === "." ? name : `${directory}/${name}`;
      if (files.has(configPath)) return [configPath];
    }
    if (directory === ".") return [];
  }
}

interface PathAlias {
  pattern: string;
  targets: string[];
}

/** The path aliases of a config, targets made repository-relative; [] when it does not parse or has none. */
function parseAliases(configPath: string, configContent: string): PathAlias[] {
  let config: unknown;
  try {
    config = Bun.JSONC.parse(configContent);
  } catch {
    return []; // a broken config only loses its aliases
  }
  const compilerOptions = isRecord(config) ? config.compilerOptions : undefined;
  if (!isRecord(compilerOptions) || !isRecord(compilerOptions.paths)) return [];
  const baseUrl = typeof compilerOptions.baseUrl === "string" ? compilerOptions.baseUrl : ".";
  const baseDirectory = posix.join(posix.dirname(configPath), baseUrl);
  const aliases: PathAlias[] = [];
  for (const [pattern, targets] of Object.entries(compilerOptions.paths)) {
    const isValidPattern = pattern.split("*").length <= 2 && Array.isArray(targets);
    if (!isValidPattern) continue;
    const targetPaths = targets.filter((target) => typeof target === "string").map((target) => posix.join(baseDirectory, target));
    aliases.push({ pattern, targets: targetPaths });
  }
  return aliases;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The targets of the alias matching `specifier`: an exact pattern first, else the wildcard with the longest prefix. */
function aliasTargets(specifier: string, aliases: readonly PathAlias[]): string[] {
  const exactAlias = aliases.find((alias) => alias.pattern === specifier);
  if (exactAlias) return exactAlias.targets;
  let bestPrefixLength = -1;
  let bestTargets: string[] = [];
  for (const { pattern, targets } of aliases) {
    const [prefix = "", suffix] = pattern.split("*");
    if (suffix === undefined) continue;
    const isMatch = specifier.length >= prefix.length + suffix.length && specifier.startsWith(prefix) && specifier.endsWith(suffix);
    if (!isMatch || prefix.length <= bestPrefixLength) continue;
    const wildcardText = specifier.slice(prefix.length, specifier.length - suffix.length);
    bestPrefixLength = prefix.length;
    bestTargets = targets.map((target) => target.replace("*", () => wildcardText));
  }
  return bestTargets;
}

/** The path a relative specifier names; it ends in `/` when the specifier can only name a directory. */
function relativeTarget(importingPath: string, specifier: string): string {
  const endsInDotSegment = /(^|\/)\.\.?$/.test(specifier);
  return posix.join(posix.dirname(importingPath), endsInDotSegment ? `${specifier}/` : specifier);
}

/** The files a path may name: a file before the index file of a directory; only the latter for the root and a path ending in `/`. */
function* scriptPathCandidates(path: string): Generator<string> {
  const normalized = posix.normalize(path).replace(/\/$/, "");
  const isOutsideRepository = normalized === ".." || normalized.startsWith("../") || path.startsWith("/");
  if (isOutsideRepository) return;
  const isRepositoryRoot = normalized === ".";
  const isDirectory = isRepositoryRoot || path.endsWith("/");
  if (!isDirectory) yield* filePathCandidates(normalized);
  const indexPath = isRepositoryRoot ? "index" : `${normalized}/index`;
  for (const added of SCRIPT_EXTENSIONS) yield indexPath + added;
}

/** The path itself, with an added extension, its TypeScript counterpart. */
function* filePathCandidates(normalized: string): Generator<string> {
  yield normalized;
  for (const added of SCRIPT_EXTENSIONS) yield normalized + added;
  const extension = posix.extname(normalized);
  const withoutExtension = normalized.slice(0, normalized.length - extension.length);
  for (const counterpart of TYPESCRIPT_COUNTERPARTS[extension] ?? []) yield withoutExtension + counterpart;
}

const resolution: ImportResolution = {
  configPaths,
  resolverFor(importingPath, files, configs) {
    const aliases = configPaths(importingPath, files).flatMap((configPath) => {
      const content = configs.get(configPath);
      return content === undefined ? [] : parseAliases(configPath, content);
    });
    return function* (specifier) {
      const isRelative = /^\.\.?(\/|$)/.test(specifier);
      const paths = isRelative ? [relativeTarget(importingPath, specifier)] : aliasTargets(specifier, aliases);
      for (const path of paths) yield* scriptPathCandidates(path);
    };
  },
};

function scriptUnit(id: string, grammar: string, codeFence: string, extensions: readonly string[]): LanguageUnit {
  const dialect: Dialect = grammar === "javascript" ? "javascript" : "typescript";
  const unit = { id, extensions, grammar, codeFence, version: VERSION, queries: queriesOf(dialect), documentation, resolution };
  return dialect === "typescript" ? { ...unit, parseableText } : unit;
}

export const typescriptUnit = scriptUnit("typescript", "typescript", "ts", [".ts", ".mts", ".cts"]);
export const tsxUnit = scriptUnit("tsx", "tsx", "tsx", [".tsx"]);
export const javascriptUnit = scriptUnit("javascript", "javascript", "js", [".js", ".mjs", ".cjs"]);
export const jsxUnit = scriptUnit("jsx", "javascript", "jsx", [".jsx"]);
