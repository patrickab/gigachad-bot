/**
 * The shape of a language unit: what the generic layer (ts/analysis/extract.ts, ts/analysis/resolve.ts) needs to read
 * one language. A unit is data plus at most small pure functions; it parses nothing, reads no file and imports nothing
 * of web-tree-sitter. The shape is not final: a language that needs more extends it by an additive optional field.
 * Also holds `directoriesAbove`, the shared path helper that the module map and ts/affected-tests.ts import too.
 *
 * ## Fields
 *
 * - `id`, `extensions` (with the dot, matched against the path's last extension), `grammar` (tree-sitter-<grammar>.wasm
 *   of @vscode/tree-sitter-wasm), `codeFence` (markdown tag of the signatures)
 * - `version`: bump it whenever the queries or functions change what an extraction holds
 * - `parseableText`: absent = a file the grammar reports errors for keeps them
 * - `queries`: absent = the unit gives the parse outcome only; each query is optional
 * - `documentation`: absent = no definition has documentation
 * - `resolution`: absent = no import mapping (`importResolution` false)
 *
 * ## Query captures and properties
 *
 * Properties are set with `(#set! <key> "<value>")`; wrap the whole pattern with its predicates in parentheses, else
 * the property attaches to the wrong pattern. A capture starting with `_` is the unit's own (for predicates).
 *
 * Definitions (`queries.definitions`): one match per name
 * - `@definition`: the node spanning the definition; its last line is the end line
 * - `@definition.start`: optional; where the start line and the signature begin (the export keyword after decorators),
 *   else at `@definition`
 * - `@definition.name`: the name; `@definition.alias` overrides it (`export { a as b } from`); property
 *   `definition.name` gives a fixed name instead (`default`)
 * - `@definition.body`: the signature ends before the earliest of these nodes (body, `=`, `;`); none = the whole node.
 *   A trailing `;` is never part of a signature; kinds "re-export" and "unknown" have none
 * - `definition.kind`: an InterfaceKind
 * - `@definition.documentation`: optional; a node holding the documentation (a docstring inside the body): its text
 *   alone is passed to `documentation` instead of the comments above
 * - `definition.exported "true"`: offered to other files. A definition without it is offered only when an export list
 *   names it (`queries.localExports`), under the listed name. The `exported` field of an offered definition is what
 *   `isExported` says over its name, the listed names and its kind, true without it
 *
 * Imports (`queries.imports`): the matches of one `@import` node form one record
 * - `@import`: the statement; its first line is the record's line
 * - `@import.source`: the module as written, without quotes; with `specifierOf`, the node whose text it reads; with
 *   `importPathSeparator`, a match may capture several (the paths of nested groups), joined in source order
 * - `@import.name`: a name of the module taken, property `import.name` a fixed one (`default`); `@import.alias`: its
 *   local binding, absent = the name itself. A name's line is the line of its capture
 * - `@import.binding`: a local bound to the whole module (namespace import); for a hand-on statement the name it is
 *   handed on as (`export * as ns from`)
 * - `import.handsOn "true"`: the statement hands the names on instead of using them (`export ... from`)
 * - `import.handsOnBindings "true"`: the statement binds its names in the file, which both uses and hands them on
 *   (a Python from-import); without names it hands on every name (a star)
 * - `import.defaultBinding "true"`: without `@import.binding`, the statement binds the module to `moduleBinding` of
 *   its specifier (a Rust `mod x;`)
 * - `import.tracksMembers "true"`: the members the file reaches through the statement's binding are counted
 *   (`@local.member.*` of the locals query) into the record's `memberUses`
 *
 * Local export lists (`queries.localExports`): one match per listed name
 * - `@export`: the statement (the line of an unknown name), `@export.local` the local name, `@export.name` the name it
 *   is exported as, absent = the local name
 * - A local bound by an import is handed on (a re-export of that import); else it takes the local definition's
 *   kind, lines, signature and documentation; else it is "unknown" at the statement's line
 *
 * Listed exports (`queries.listedExports`): `@export.listed`, a name the file lists as exported (`__all__`); the
 * listed names are passed to `isExported`
 *
 * Locals (`queries.locals`): what counts the uses of the names an import binds
 * - `@local.reference`: an identifier naming something; `@local.definition`: an identifier declaring a local
 * - `@local.scope`: a node a local is declared in (its nearest one); a reference inside a scope declaring its name is
 *   shadowed and not counted; the file's top level is no scope
 * - `@local.ignore`: a node whose identifiers, itself included, are never references (the import statements, export
 *   lists, a member name after a dot)
 * - `@local.member.binding` with `@local.member.name` in one match: a member reached through a binding
 *   (`binding.Member`); counted for a binding of an import tracking members, unless ignored or shadowed as above
 *
 * Comments (`queries.comments`): `@comment` nodes. The comments starting their line that end directly above a
 * definition's start line, each directly above the next, are passed to `documentation` in file order
 */
import type { LanguageId } from "../types.ts";
import type { InterfaceKind } from "../../notes/types.ts";

/** `a/b/c.py` -> `.`, `a`, `a/b`. */
export function directoriesAbove(path: string): string[] {
  const directorySegments = path.split("/").slice(0, -1);
  return [".", ...directorySegments.map((_segment, depth) => directorySegments.slice(0, depth + 1).join("/"))];
}

export interface LanguageUnit {
  id: LanguageId;
  extensions: readonly string[];
  grammar: string;
  codeFence: string;
  version: number;
  queries?: UnitQueries;
  /**
   * The documentation of a definition, markers stripped, "" for none: from the texts of the comments directly above it,
   * or from the one text of its `@definition.documentation` node.
   */
  documentation?: (commentTexts: readonly string[]) => string;
  /**
   * `content` with the valid forms the grammar cannot read replaced by equally long ones it can. Asked only for a file
   * that parsed with errors and used only when the answer parses without; every node still gives the text of `content`.
   */
  parseableText?: (content: string) => string;
  /** The `exported` field of a definition named `name` of `kind`, given the names of `queries.listedExports`. Absent: true. */
  isExported?: (name: string, listedNames: ReadonlySet<string>, kind: InterfaceKind) => boolean;
  /** The specifier of the text of an `@import.source` node (a quoted string literal). Absent: the text itself. */
  specifierOf?: (sourceText: string) => string;
  /** Joins the `@import.source` captures of one match (Rust `a::{b::{C}}` gives `a` and `b`: "a::b"). Absent: one capture. */
  importPathSeparator?: string;
  /** The local a module is bound to by an import with property `import.defaultBinding` (the last segment of a Rust path). */
  moduleBinding?: (specifier: string) => string;
  resolution?: ImportResolution;
}

export interface UnitQueries {
  definitions?: string;
  imports?: string;
  localExports?: string;
  listedExports?: string;
  locals?: string;
  comments?: string;
}

export interface ImportResolution {
  /** The config files (repository-relative) the import resolution of `importingPath` reads, nearest first. */
  configPaths?(importingPath: string, files: ReadonlySet<string>): string[];
  /**
   * The candidate function of one importing file: specifier -> repository-relative paths it may map to, in resolution
   * order, whether or not they exist; read only up to the first that exists, so long lists are built lazily.
   * `configs` holds the content of the config files `configPaths` named, where known.
   */
  resolverFor(importingPath: string, files: ReadonlySet<string>, configs: ReadonlyMap<string, string>): (specifier: string) => Iterable<string>;
  /**
   * Where a name a statement takes may itself be a module (Python `from pkg import a`): the specifier of that module.
   * A name whose module resolves to a file becomes a record of its own that takes that file whole.
   */
  submoduleSpecifier?(specifier: string, name: string): string;
}
