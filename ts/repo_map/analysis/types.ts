/**
 * The shapes of repo-map's source analysis (contract repo-map-source-analysis): what ts/analysis/index.ts answers per file.
 *
 * - Internal to repo-map: not exported from the package entry
 * - Every shape is plain data; no tree-sitter object ever reaches a consumer
 */
import type { InterfaceKind } from "../notes/types.ts";

/** Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust". */
export type LanguageId = string;

/** What repo-map can do with a file, decided by its path alone. */
export type LanguageSupport =
  | { language: null; grammar: false; importResolution: false }
  | {
      language: LanguageId;
      grammar: true;
      /** false: definitions only, no edges, no cross-file counts. */
      importResolution: boolean;
      /** The markdown code-fence tag of the language's signatures. */
      codeFence: string;
    };

/** How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree. */
export type ParseOutcome = "ok" | "errors" | "failed" | "no-grammar";

export interface ImportedName {
  /** The name as the imported module exports it; "default" for a default import. */
  name: string;
  /** The local binding (the alias, else the name). */
  local: string;
}

/** One import statement's reach into one module. */
export interface ImportRecord {
  /** The module as written (specifier, package path, include path). */
  specifier: string;
  /** 1-based line of the statement. */
  line: number;
  /**
   * Repository-relative paths the specifier may map to, in resolution order, whether or not they exist; [] without import resolution
   * or for an external module.
   */
  candidates: string[];
  /** The files of `AnalysisContext.files` the first candidate with any gives, the importing file left out, sorted. */
  resolved: string[];
  /** The names the statement takes; [] when it names nothing (whole module, namespace, side effect, include, package). */
  names: ImportedName[];
  /** True when the statement names nothing of this module. */
  wholeModule: boolean;
  /** Where the unit tracks it: each member the file reaches through the module's binding -> how often. */
  memberUses?: Record<string, number>;
  /** True: the statement puts the module's exported names in scope without a binding. Absent: false. */
  open?: boolean;
}

/** A top-level definition another file can name (members of a type are none). */
export interface Definition {
  name: string;
  kind: InterfaceKind;
  /** By the language's rule; false: importable although the rule marks it private, or not offered to other files. */
  exported: boolean;
  /** 1-based, of the export or definition keyword, never of a comment or decorator. */
  startLine: number;
  /** 1-based, >= startLine; the definition's last line, its body included. */
  endLine: number;
  /** The definition up to its body or value; "" when the language gives none and for kinds "re-export" and "unknown". */
  signature: string;
  /** The whole doc comment or docstring, markers stripped, line breaks kept; "" when none. */
  documentation: string;
}

/** A name a file hands on from a resolved file; `name` null = the whole module, `exportedName` null = a star. */
export interface ReExport {
  path: string;
  name: string | null;
  exportedName: string | null;
  line: number;
}

/** How often the file references the local binding of a name an import statement takes. */
export interface NameUse {
  path: string;
  name: string;
  useCount: number;
}

export interface FileAnalysis {
  path: string;
  support: LanguageSupport;
  outcome: ParseOutcome;
  /** Sorted by line; resolved and unresolved alike. */
  imports: ImportRecord[];
  /** Sorted by startLine then name; the first definition of a name decides; a name absent is unknown to the file. */
  definitions: Definition[];
  reExports: ReExport[];
  /** One per name of an import record that resolves to exactly one file. */
  nameUses: NameUse[];
  /** Present exactly when the file has an `open` import. */
  openReferences?: Record<string, number>;
}

export interface AnalysisInput {
  path: string;
  content: string;
}

export interface AnalysisContext {
  /** The files imports may resolve to (repository-relative POSIX). */
  files: ReadonlySet<string>;
  /** Path -> content of every config file `configPathsFor` named for the inputs; a missing one = absent config. */
  configs: ReadonlyMap<string, string>;
  /** The store directory of resolveStore (ts/store.ts); null = no cache. */
  storeDirectory: string | null;
}
