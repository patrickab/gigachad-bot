/**
 * The language unit for Rust.
 *
 * - Exported: any `pub` item, `#[macro_export]` macros and the names of a `pub use`
 * - Imports resolve within the crate of the nearest Cargo.toml; other crates stay unresolved
 */
import { posix } from "node:path";
import { commentDocumentation } from "./comments.ts";
import type { ImportResolution, LanguageUnit } from "./unit.ts";

const VERSION = 3;
const CRATE_FILE_NAME = "Cargo.toml";
const CRATE_SOURCE_DIRECTORY = "src";
const CRATE_ROOT_FILES = ["lib.rs", "main.rs"];
const DIRECTORY_MODULE_FILES = [...CRATE_ROOT_FILES, "mod.rs"];
const MODULE_FILE_EXTENSION = ".rs";
const PATH_SEPARATOR = "::";
const ATTRIBUTE_PREFIX = "#";

const ITEMS: readonly { node: string; rest: string; kind: string }[] = [
  { node: "function_item", rest: `name: (identifier) @definition.name body: (block) @definition.body`, kind: "function" },
  { node: "macro_definition", rest: `name: (identifier) @definition.name "{"? @definition.body`, kind: "function" },
  { node: "struct_item", rest: `name: (type_identifier) @definition.name body: (field_declaration_list)? @definition.body`, kind: "class" },
  { node: "union_item", rest: `name: (type_identifier) @definition.name body: (field_declaration_list) @definition.body`, kind: "class" },
  { node: "enum_item", rest: `name: (type_identifier) @definition.name body: (enum_variant_list) @definition.body`, kind: "type" },
  { node: "trait_item", rest: `name: (type_identifier) @definition.name body: (declaration_list) @definition.body`, kind: "type" },
  { node: "type_item", rest: `name: (type_identifier) @definition.name`, kind: "type" },
  { node: "const_item", rest: `name: (identifier) @definition.name "=" @definition.body`, kind: "constant" },
  { node: "static_item", rest: `name: (identifier) @definition.name "=" @definition.body`, kind: "constant" },
];

/** The local names a `use` argument binds, groups nested one level. */
function boundNames(capture: string): string {
  const groupEntry = `[(identifier) @${capture} (scoped_identifier name: (_) @${capture}) (use_as_clause alias: (_) @${capture})]`;
  return `[
    (scoped_identifier name: (_) @${capture})
    (use_as_clause alias: (_) @${capture})
    (scoped_use_list list: (use_list ${groupEntry}))
    (scoped_use_list list: (use_list (scoped_use_list list: (use_list ${groupEntry}))))]`;
}

const PUBLIC_USE = `(use_declaration (visibility_modifier) argument: ${boundNames("definition.name")})`;

const DEFINITIONS_QUERY = [
  ...ITEMS.map(({ node, rest, kind }) => `((source_file (${node} ${rest}) @definition)
  (#set! definition.kind "${kind}") (#set! definition.exported "true"))`),
  `((source_file ${PUBLIC_USE} @definition) (#set! definition.kind "re-export") (#set! definition.exported "true"))`,
].join("\n");

const LISTED_EXPORTS_QUERY = [
  ...ITEMS.filter(({ node }) => node !== "macro_definition").map(
    ({ node }) => `(source_file (${node} (visibility_modifier) name: (_) @export.listed))`,
  ),
  `(source_file (use_declaration (visibility_modifier) argument: ${boundNames("export.listed")}))`,
  `(source_file (attribute_item (attribute (identifier) @_attribute)) . (macro_definition name: (_) @export.listed)
  (#eq? @_attribute "macro_export"))`,
].join("\n");

// Nested groups are read one level deep
const NAMED = `(scoped_identifier path: (_) @import.source name: (_) @import.name) @import`;
const ALIASED = `(use_as_clause path: (scoped_identifier path: (_) @import.source name: (_) @import.name) alias: (_) @import.alias) @import`;
const WILDCARD = `(use_wildcard . (_) @import.source) @import`;

function groupNames(groupPath: string): string[] {
  const group = (entry: string) => `(scoped_use_list path: (_) @import.source list: (use_list ${entry})) @import`;
  return [
    group(`(identifier) @import.name`),
    group(`(use_as_clause path: (identifier) @import.name alias: (_) @import.alias)`),
    `(${group(`(self)`)} (#set! import.defaultBinding "true") (#set! import.tracksMembers "true"))`,
  ].map((pattern) => groupPath.replace("$", pattern));
}

function groupEntries(groupPath: string): string[] {
  return [NAMED, ALIASED, WILDCARD].map((entry) =>
    groupPath.replace("$", `(scoped_use_list path: (_) @import.source list: (use_list ${entry}))`),
  );
}

const TOP_LEVEL = "$";
const NESTED = `(scoped_use_list path: (_) @import.source list: (use_list $))`;

const USE_ARGUMENTS = [
  NAMED,
  ALIASED,
  `(use_as_clause path: (identifier) @import.source alias: (_) @import.binding) @import`,
  `(identifier) @import.source @import`,
  WILDCARD,
  ...groupNames(TOP_LEVEL),
  ...groupNames(NESTED),
  ...groupEntries(TOP_LEVEL),
];

function usePatterns(argument: string): string {
  return `((use_declaration argument: ${argument}) @_use (#not-match? @_use "^pub"))
((use_declaration argument: ${argument}) @_use (#match? @_use "^pub") (#set! import.handsOnBindings "true"))`;
}

const IMPORTS_QUERY = `${USE_ARGUMENTS.map(usePatterns).join("\n")}
((mod_item name: (identifier) @import.source !body) @import (#set! import.defaultBinding "true") (#set! import.tracksMembers "true"))`;

const LOCALS_QUERY = `
[(function_item) (closure_expression) (block) (for_expression) (match_arm) (if_expression) (while_expression)] @local.scope
(parameter pattern: (identifier) @local.definition)
(closure_parameters (identifier) @local.definition)
(let_declaration pattern: (identifier) @local.definition)
(let_condition pattern: (identifier) @local.definition)
(for_expression pattern: (identifier) @local.definition)
(match_pattern (identifier) @local.definition)
(tuple_pattern (identifier) @local.definition)
(tuple_struct_pattern type: (_) (identifier) @local.definition)
(ref_pattern (identifier) @local.definition)
(mut_pattern (identifier) @local.definition)
(captured_pattern . (identifier) @local.definition)
(slice_pattern (identifier) @local.definition)
(or_pattern (identifier) @local.definition)
(field_pattern name: (shorthand_field_identifier) @local.definition)
(field_pattern pattern: (identifier) @local.definition)
(identifier) @local.reference
(type_identifier) @local.reference
(scoped_identifier name: (identifier) @local.ignore)
(scoped_type_identifier name: (type_identifier) @local.ignore)
(field_expression field: (_) @local.ignore)
[(use_declaration) (mod_item)] @local.ignore
(scoped_identifier path: (identifier) @local.member.binding name: (identifier) @local.member.name)
(scoped_type_identifier path: (identifier) @local.member.binding name: (type_identifier) @local.member.name)
`;

const COMMENTS_QUERY = `
(line_comment) @comment
(block_comment) @comment
(attribute_item) @comment
`;

const documentationOfComments = commentDocumentation(["///"]);

function documentation(commentTexts: readonly string[]): string {
  return documentationOfComments(commentTexts.filter((text) => !text.startsWith(ATTRIBUTE_PREFIX)));
}

function isExported(name: string, listedNames: ReadonlySet<string>): boolean {
  return listedNames.has(name);
}

function moduleBinding(specifier: string): string {
  const separatorIndex = specifier.lastIndexOf(PATH_SEPARATOR);
  return separatorIndex === -1 ? specifier : specifier.slice(separatorIndex + PATH_SEPARATOR.length);
}

function crateFile(importingPath: string, files: ReadonlySet<string>): string | null {
  for (let directory = posix.dirname(importingPath); ; directory = posix.dirname(directory)) {
    const candidate = posix.join(directory, CRATE_FILE_NAME);
    if (files.has(candidate)) return candidate;
    if (directory === ".") return null;
  }
}

function moduleDirectoryOf(path: string): string {
  const fileName = posix.basename(path);
  return DIRECTORY_MODULE_FILES.includes(fileName) ? posix.dirname(path) : path.slice(0, -MODULE_FILE_EXTENSION.length);
}

function moduleFiles(directory: string, crateSource: string | null): string[] {
  if (directory === crateSource) return CRATE_ROOT_FILES.map((fileName) => posix.join(directory, fileName));
  return [directory + MODULE_FILE_EXTENSION, posix.join(directory, "mod.rs")];
}

/** The files the module path may name; [] for another crate. */
function moduleCandidates(importingPath: string, specifier: string, crateSource: string | null, files: ReadonlySet<string>): string[] {
  const [firstSegment = "", ...otherSegments] = specifier.split(PATH_SEPARATOR);
  const ownModuleDirectory = moduleDirectoryOf(importingPath);
  let directory: string;
  let segments = otherSegments;
  if (firstSegment === "crate") {
    if (crateSource === null) return [];
    directory = crateSource;
  } else if (firstSegment === "self" || firstSegment === "super") {
    directory = ownModuleDirectory;
    segments = [firstSegment, ...otherSegments];
    while (segments[0] === "self" || segments[0] === "super") {
      if (segments[0] === "super") directory = posix.dirname(directory);
      segments = segments.slice(1);
    }
  } else {
    const isLocalModule = moduleFiles(posix.join(ownModuleDirectory, firstSegment), crateSource).some((file) => files.has(file));
    if (!isLocalModule) return [];
    directory = ownModuleDirectory;
    segments = [firstSegment, ...otherSegments];
  }
  return moduleFiles(posix.join(directory, ...segments), crateSource);
}

const resolution: ImportResolution = {
  configPaths(importingPath, files) {
    const found = crateFile(importingPath, files);
    return found === null ? [] : [found];
  },
  resolverFor(importingPath, files) {
    const found = crateFile(importingPath, files);
    const crateSource = found === null ? null : posix.join(posix.dirname(found), CRATE_SOURCE_DIRECTORY);
    return (specifier) => moduleCandidates(importingPath, specifier, crateSource, files);
  },
  submoduleSpecifier: (specifier, name) => specifier + PATH_SEPARATOR + name,
};

export const rustUnit: LanguageUnit = {
  id: "rust",
  extensions: [".rs"],
  grammar: "rust",
  codeFence: "rust",
  version: VERSION,
  queries: {
    definitions: DEFINITIONS_QUERY,
    imports: IMPORTS_QUERY,
    listedExports: LISTED_EXPORTS_QUERY,
    locals: LOCALS_QUERY,
    comments: COMMENTS_QUERY,
  },
  documentation,
  isExported,
  moduleBinding,
  importPathSeparator: PATH_SEPARATOR,
  resolution,
};
