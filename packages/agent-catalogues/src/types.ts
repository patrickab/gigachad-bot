// The public types of agent-catalogues: a source of the store, what it offers and the content it delivers. The two
// kinds of catalogue are told apart by `"entries" in catalogue`.
import type { InstallContent, LibraryItemKind, LibraryOrigin } from "harness-bridge";

export type CatalogueEntry = {
  kind: LibraryItemKind;
  /** To show: the source's display name, else its name. */
  name: string;
  description: string;
  /** `catalogue` and `entry` stay the same over versions; `label` names the source; `url` is a page about the entry. */
  origin: LibraryOrigin;
  /** The plugin a single skill lies in, e.g. `legal`. */
  group: string | null;
  /** Equal for one plugin that two catalogues list; null when not comparable. */
  location: string | null;
};

/** Content for the library's `preview` and `install`. The caller calls `release` when done, which deletes the download. */
export type LoadedContent = { content: InstallContent; origin: LibraryOrigin; release(): Promise<void> };

type CatalogueBase = {
  /** Unique per kind; the `catalogue` of its entries' origin. */
  id: string;
  label: string;
  kind: LibraryItemKind;
  /** The entry in its present version; null when the catalogue does not hold it (any more). */
  find(entry: string, signal?: AbortSignal): Promise<CatalogueEntry | null>;
  /**
   * Rejects `EngineError`: `not_found` for an unknown entry, `invalid_input` with a reason for the owner when it cannot
   * be used here, `unavailable` when the source does not answer.
   */
  load(entry: string, signal?: AbortSignal): Promise<LoadedContent>;
};

/** A source small enough to be read as a whole. */
export type WholeCatalogue = CatalogueBase & { entries(signal?: AbortSignal): Promise<CatalogueEntry[]> };

/** A source that only its own search reaches. `cursor` is opaque. */
export type SearchedCatalogue = CatalogueBase & {
  search(request: {
    query: string;
    cursor?: string;
    signal?: AbortSignal;
  }): Promise<{ entries: CatalogueEntry[]; nextCursor: string | null }>;
};

export type Catalogue = WholeCatalogue | SearchedCatalogue;
