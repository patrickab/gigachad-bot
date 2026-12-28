/** The types of repo-map's source analysis: what it reports about each file. Plain data only. */
import type { InterfaceKind } from "../notes/types.ts";

/** e.g. "typescript", "tsx", "python". */
export type LanguageId = string;

export type LanguageSupport =
  | { language: null; grammar: false; importResolution: false }
  | {
      language: LanguageId;
      grammar: true;
      /** false: definitions only, no edges, no cross-file counts. */
      importResolution: boolean;
      codeFence: string;
    };

/** "errors": the tree has error or missing nodes but is still used; "failed": no tree. */
export type ParseOutcome = "ok" | "errors" | "failed" | "no-grammar";

export interface ImportedName {
  /** As the imported module exports it; "default" for a default import. */
  name: string;
  local: string;
}

/** One import statement's reach into one module. */
export interface ImportRecord {
  /** The module as written. */
  specifier: string;
  /** 1-based. */
  line: number;
  /** Empty for no match, an external module or the importing file itself. */
  resolved: string[];
  /** Empty when the statement names nothing, e.g. a namespace or side-effect import. */
  names: ImportedName[];
  /** The statement takes the module as a whole. */
  wholeModule: boolean;
  /** How often each member is reached through the module's binding; only for languages that count this. */
  memberUses?: Record<string, number>;
  /** Set for an `import type` or `export type` statement, which loads nothing at run time. */
  isTypeOnly?: true;
}

/** A top-level definition another file can name. */
export interface Definition {
  name: string;
  kind: InterfaceKind;
  /** false: private by the language's rule (though importable) or not offered to other files. */
  exported: boolean;
  /** 1-based line of the export or definition keyword, not of a comment or decorator. */
  startLine: number;
  /** The last line, body included. */
  endLine: number;
  /** The definition up to its body or value; may be "". */
  signature: string;
  /** Markers stripped, line breaks kept; "" when none. */
  documentation: string;
}

/** A name a file re-exports from another; `name` null = the whole module, `exportedName` null = a star. */
export interface ReExport {
  path: string;
  name: string | null;
  exportedName: string | null;
  line: number;
}

/** How often the file references a name it imports. */
export interface NameUse {
  path: string;
  name: string;
  useCount: number;
}

export interface FileAnalysis {
  path: string;
  support: LanguageSupport;
  outcome: ParseOutcome;
  /** Sorted by line. */
  imports: ImportRecord[];
  /** Sorted by startLine then name; one per name. */
  definitions: Definition[];
  reExports: ReExport[];
  /** Only for imports that resolve to exactly one file. */
  nameUses: NameUse[];
}

export interface AnalysisInput {
  path: string;
  content: string;
}

export interface AnalysisContext {
  /** The files imports may resolve to, as repository-relative POSIX paths. */
  files: ReadonlySet<string>;
  /** Path -> content of each config file `configPathsFor` named; a missing one counts as absent. */
  configs: ReadonlyMap<string, string>;
  /** null = no cache. */
  storeDirectory: string | null;
}
