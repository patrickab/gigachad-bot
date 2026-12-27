/** The shape of a language unit: the tree-sitter queries and small functions that describe one language. */
import type { LanguageId } from "../types.ts";
import type { InterfaceKind } from "../../notes/types.ts";

/** `a/b/c.py` -> `.`, `a`, `a/b`. */
export function directoriesAbove(path: string): string[] {
  const directorySegments = path.split("/").slice(0, -1);
  return [".", ...directorySegments.map((_segment, depth) => directorySegments.slice(0, depth + 1).join("/"))];
}

export interface LanguageUnit {
  id: LanguageId;
  /** With the dot. */
  extensions: readonly string[];
  grammar: string;
  codeFence: string;
  // Bump whenever the queries or functions change what an extraction holds: cached ones are keyed by it
  version: number;
  queries?: UnitQueries;
  /** From the comments directly above, or from the `@definition.documentation` node; "" for none. */
  documentation?: (commentTexts: readonly string[]) => string;
  /** `content` with valid forms the grammar cannot read replaced by equally long ones it can. */
  parseableText?: (content: string) => string;
  /** `listedNames` come from `queries.listedExports`. Absent: every definition is exported. */
  isExported?: (name: string, listedNames: ReadonlySet<string>, kind: InterfaceKind) => boolean;
  /** The specifier in an `@import.source` node's text. Absent: the text itself. */
  specifierOf?: (sourceText: string) => string;
  /** Joins the `@import.source` captures of one match (Rust `a::{b::{C}}` -> `a::b`). Absent: one capture. */
  importPathSeparator?: string;
  /** The local bound by an import with `import.defaultBinding`. */
  moduleBinding?: (specifier: string) => string;
  resolution?: ImportResolution;
}

/**
 * The tree-sitter queries of a unit.
 *
 * - Set properties with `(#set! <key> "<value>")`, the pattern and its predicates wrapped in parentheses
 * - Captures starting with `_` are free for predicates
 */
export interface UnitQueries {
  /**
   * One match per name.
   *
   * - `@definition` spans the definition; `@definition.start` moves its start line and signature start
   * - `@definition.name`, overridden by `@definition.alias` or the property `definition.name`
   * - `@definition.body` ends the signature; `@definition.documentation` replaces the comments above
   * - Properties: `definition.kind` (an InterfaceKind), `definition.exported "true"` (offered to other files;
   *   else only when a local export list names it)
   */
  definitions?: string;
  /**
   * The matches of one `@import` statement form one record.
   *
   * - `@import.source`: the module; `@import.name`, `@import.alias`: a name taken and its local
   * - `@import.binding`: a local bound to the whole module
   * - Properties: `import.name` (fixed name), `import.handsOn` (re-exports only), `import.handsOnBindings`
   *   (uses and re-exports), `import.defaultBinding` (binds `moduleBinding`), `import.tracksMembers`
   */
  imports?: string;
  /** One match per listed name: `@export` the statement, `@export.local`, `@export.name` when renamed. */
  localExports?: string;
  /** `@export.listed`: a name the file lists as exported (`__all__`). */
  listedExports?: string;
  /**
   * Counts the uses of imported names.
   *
   * - `@local.reference`, `@local.definition`, and `@local.scope` within which a definition shadows
   * - `@local.ignore`: a node holding no references
   * - `@local.member.binding` with `@local.member.name`: a member reached through a binding
   */
  locals?: string;
  /** `@comment` nodes. */
  comments?: string;
}

export interface ImportResolution {
  /** The config files the resolution of `importingPath` reads, nearest first. */
  configPaths?(importingPath: string, files: ReadonlySet<string>): string[];
  /** Maps a specifier to the paths it may name, existing or not; the first that exists wins. */
  resolverFor(importingPath: string, files: ReadonlySet<string>, configs: ReadonlyMap<string, string>): (specifier: string) => Iterable<string>;
  /** The specifier of an imported name that may itself be a module (Python `from pkg import a`). */
  submoduleSpecifier?(specifier: string, name: string): string;
}
