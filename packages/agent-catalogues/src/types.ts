// Public types of agent-catalogues: what a source of the store offers (`CatalogueEntry`), the content it delivers for
// harness-bridge's library (`LoadedContent`) and the two kinds of catalogue, told apart by `"entries" in catalogue`.
// Holds shapes only; exported whole from `index.ts`. A catalogue installs nothing and knows no library file or route.
import type { InstallContent, LibraryItemKind, LibraryOrigin } from "harness-bridge";

export type CatalogueEntry = {
  kind: LibraryItemKind;
  /** To show: the source's display name, else its name. */
  name: string;
  /** May be empty. */
  description: string;
  /** `catalogue` and `entry` stay the same over versions; `label` names the source; `url`: a page about the entry. */
  origin: LibraryOrigin;
  /** The plugin a single skill lies in, e.g. `legal`. */
  group: string | null;
  /** Repository address and folder without a version: equal for one plugin that two catalogues list. null: not comparable. */
  location: string | null;
};

/** Content ready for the library's `preview` and `install`. The caller calls `release` once done with it, which deletes the download. */
export type LoadedContent = { content: InstallContent; origin: LibraryOrigin; release(): Promise<void> };

type CatalogueBase = {
  /** Unique per kind; the `catalogue` of its entries' origin. */
  id: string;
  label: string;
  kind: LibraryItemKind;
  /** The entry in its present version; null: not in the catalogue (any more). */
  find(entry: string, signal?: AbortSignal): Promise<CatalogueEntry | null>;
  /**
   * Rejects `EngineError`: `not_found` for an unknown entry, `invalid_input` when it cannot be used here (the message
   * says why and is shown to the owner), `unavailable` when the source does not answer.
   */
  load(entry: string, signal?: AbortSignal): Promise<LoadedContent>;
};

/** Hand-picked or maintained sources, small enough to be read as a whole. */
export type WholeCatalogue = CatalogueBase & { entries(signal?: AbortSignal): Promise<CatalogueEntry[]> };

/** Too large to be read as a whole; only its own search reaches it. `cursor` is opaque. */
export type SearchedCatalogue = CatalogueBase & {
  search(request: {
    query: string;
    cursor?: string;
    signal?: AbortSignal;
  }): Promise<{ entries: CatalogueEntry[]; nextCursor: string | null }>;
};

export type Catalogue = WholeCatalogue | SearchedCatalogue;
