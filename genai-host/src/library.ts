/**
 * The store over HTTP (contract library-http): one list of what can be installed and what is, joined from the
 * catalogues, the machine's one library, the owner's own agents and connectors added by their address.
 *
 * - `GET /library/items?kind=&source=&query=&cursor=` -> `StoreItemPage`; `GET /library/item?kind=&catalogue=&entry=`,
 *   `POST /library/install` `{kind, catalogue, entry}` and `POST /library/connectors` `{url, name?}` -> `StoreItemDetail`;
 *   `DELETE /library/items/{installedId}` -> 204. A refusal answers `{error}`, one sentence the owner reads
 * - Consumes: `agent-catalogues` (how a source is read stays there), harness-bridge's library and `connectorAt`
 * - Served behind the full token by `server.ts`; keeps no state
 *
 * Invariants:
 * - An installed item stays listed whatever its catalogue does; only a list with nothing to show fails with its sources
 * - A download is released however the request ends. A client that goes away ends a read, never an install
 */
import { createHash } from "node:crypto";
import type { Catalogue, CatalogueEntry, LoadedContent, WholeCatalogue } from "agent-catalogues";
import {
  connectorAt,
  EngineError,
  loginId,
  type AgentSource,
  type Connector,
  type Library,
  type LibraryItem,
  type LibraryItemKind,
} from "harness-bridge";
import { asRecord } from "./json.ts";

const ITEMS_PATH = "/library/items";
const ITEM_KINDS: readonly string[] = ["agent", "skill", "connector"] satisfies LibraryItemKind[];
const OWN_CATALOGUE = "own";
const OWN_LABEL = "Your own";
const ADDRESS_CATALOGUE = "address";
const ADDRESS_LABEL = "Added by address";
const INSTALLED_SOURCE = "installed";
const PAGE_SIZE = 50;
/** Below the 120 s the backend waits. */
const DOWNLOAD_LIMIT_MS = 90_000;
/** A list does not wait longer to learn whether an installed item has an update. */
const UPDATE_CHECK_LIMIT_MS = 5_000;
const CLIENT_CLOSED_REQUEST = 499;

export type StoreItem = {
  kind: LibraryItemKind;
  catalogue: string;
  entry: string;
  name: string;
  description: string;
  source: string;
  group: string | null;
  url: string | null;
  state: "available" | "installed" | "update_available";
  installedId: string | null;
};

export type StoreItemDetail = StoreItem &
  Pick<LibraryItem, "contains" | "unapplied"> & {
    connection: string | null;
    logins: string[];
  };

export type StoreItemPage = { items: StoreItem[]; nextCursor: string | null; notice: string | null };

export type LibraryRoutesOptions = {
  library: Library;
  catalogues: readonly Catalogue[];
  ownAgents: AgentSource;
};

export type LibraryRoutes = {
  /** The answer to a request for one of the paths above, undefined for any other path. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
};

/** `catalogueEntry`: what the catalogue offers now; its name can differ from the installed one and is searched too. */
type Listed = { item: StoreItem; catalogueEntry: CatalogueEntry | null };

type ItemIdentity = { kind: LibraryItemKind; catalogue: string; entry: string };

/** What the sources that answered gave, and the labels of those that did not. */
type SourcesRead<Result> = { results: Result[]; failedLabels: string[] };

type Handler = (request: Request, url: URL) => Promise<Response>;

export function createLibraryRoutes({ library, catalogues, ownAgents }: LibraryRoutesOptions): LibraryRoutes {
  function catalogueOf({ kind, catalogue }: Omit<ItemIdentity, "entry">): Catalogue | undefined {
    return catalogues.find((candidate) => candidate.kind === kind && candidate.id === catalogue);
  }

  async function installedItems(kind: LibraryItemKind): Promise<LibraryItem[]> {
    return (await library.list()).filter((item) => item.kind === kind);
  }

  async function ownItems(): Promise<StoreItem[]> {
    const agents = await ownAgents.listAgents();
    return agents.map(({ ref, agent }) => ownItem(ref.id, agent));
  }

  /** What the item's catalogue offers now; null when it lost the item or cannot be asked. */
  async function presentEntry(item: LibraryItem, signal: AbortSignal): Promise<CatalogueEntry | null> {
    const { catalogue, entry } = item.origin;
    const limit = AbortSignal.any([signal, AbortSignal.timeout(UPDATE_CHECK_LIMIT_MS)]);
    try {
      return (await catalogueOf({ kind: item.kind, catalogue })?.find(entry, limit)) ?? null;
    } catch (error) {
      console.warn(`genai-host: no update check of ${item.name} in ${catalogue}: ${String(error)}`);
      return null;
    }
  }

  async function list(request: Request, url: URL): Promise<Response> {
    const kind = itemKind(url.searchParams.get("kind"));
    const source = url.searchParams.get("source") ?? undefined;
    const query = url.searchParams.get("query")?.trim() ?? "";
    const cursor = url.searchParams.get("cursor") ?? undefined;
    const signal = readLimit(request);

    const catalogue = source === undefined ? undefined : catalogueOf({ kind, catalogue: source });
    const isSearched = catalogue !== undefined && !("entries" in catalogue);
    if (isSearched) {
      const [installed, found] = await Promise.all([
        installedItems(kind),
        catalogue.search({ query, cursor, signal }),
      ]);
      const items = uniqueEntries(found.entries).map((entry) => listedEntry(entry, installed).item);
      return Response.json({ items, nextCursor: found.nextCursor, notice: null } satisfies StoreItemPage);
    }

    const isOwnAgents = source === OWN_CATALOGUE && kind === "agent";
    const isKnownSource = source === undefined || source === INSTALLED_SOURCE || isOwnAgents || catalogue !== undefined;
    if (!isKnownSource) throw new EngineError("invalid_input", `The store has no source "${source}" for this kind of item.`);

    const { results, failedLabels } = await listedItems(kind, source, signal);
    if (results.length === 0 && failedLabels.length > 0) {
      throw new EngineError("unavailable", `${failedLabels.join(" and ")} could not be read. Try again later.`);
    }
    const notice = failedLabels.length > 0 ? `${failedLabels.join(" and ")} could not be read, so items may be missing.` : null;
    const page = pageOf(sortedMatches(results, query), cursor);
    return Response.json({ ...page, notice } satisfies StoreItemPage);
  }

  /** Everything `source` holds, without one: the owner's agents, all installed items and all whole catalogues. */
  async function listedItems(kind: LibraryItemKind, source: string | undefined, signal: AbortSignal): Promise<SourcesRead<Listed>> {
    const asksOwn = kind === "agent" && (source === undefined || source === OWN_CATALOGUE);
    const asksInstalled = (item: LibraryItem) =>
      source === undefined || source === INSTALLED_SOURCE || source === item.origin.catalogue;
    const askedCatalogues = catalogues
      .filter((catalogue): catalogue is WholeCatalogue => "entries" in catalogue)
      .filter((catalogue) => catalogue.kind === kind && (source === undefined || source === catalogue.id));

    const [installed, own, offered] = await Promise.all([
      installedItems(kind),
      readSources(asksOwn ? [{ label: OWN_LABEL, read: ownItems }] : []),
      readSources(askedCatalogues.map((catalogue) => ({ label: catalogue.label, read: () => catalogue.entries(signal) }))),
    ]);

    const entries = uniqueEntries(offered.results);
    const listedInstalled = installed.filter(asksInstalled).map(async (item): Promise<Listed> => {
      const isCatalogueAsked = askedCatalogues.some(({ id }) => id === item.origin.catalogue);
      const read = entries.find((entry) => isInstalledFrom(item, entry)) ?? null;
      const catalogueEntry = isCatalogueAsked ? read : await presentEntry(item, signal);
      return { item: installedItem(item, catalogueEntry), catalogueEntry };
    });
    const available = withoutRepeatedLocations(entries, installed)
      .map((entry) => listedEntry(entry, installed))
      .filter(({ item }) => item.state === "available");
    return {
      results: [
        ...own.results.map((item) => ({ item, catalogueEntry: null })),
        ...(await Promise.all(listedInstalled)),
        ...available,
      ],
      failedLabels: [...own.failedLabels, ...offered.failedLabels],
    };
  }

  async function read(request: Request, url: URL): Promise<Response> {
    const asked = itemIdentity(Object.fromEntries(url.searchParams));
    const signal = readLimit(request);
    if (asked.catalogue === OWN_CATALOGUE) {
      const own = asked.kind === "agent" ? await ownItems() : [];
      const item = own.find(({ entry }) => entry === asked.entry);
      if (!item) throw unknownItem();
      return Response.json(detailWithoutContent(item));
    }

    const installed = (await library.list()).find((item) => isInstalledFrom(item, { kind: asked.kind, origin: asked }));
    if (installed) return Response.json(await installedDetail(installed, signal));
    return Response.json(await availableDetail(asked, signal));
  }

  /** Downloads the item to say what installing it would give. */
  async function availableDetail(asked: ItemIdentity, signal: AbortSignal): Promise<StoreItemDetail> {
    const catalogue = catalogueOf(asked);
    if (!catalogue) throw unknownItem();
    return withDownload(catalogue, asked.entry, signal, async ({ content, origin }) => {
      // After the download: `find` may repeat an earlier failure, which a successful `load` replaces.
      const entry = await catalogue.find(asked.entry, signal);
      if (!entry) throw unknownItem();
      const { contains, unapplied } = await library.preview(content, origin);
      const connection = content.kind === "connector" ? connectionText(content.connector) : null;
      return { ...availableItem(entry), contains, unapplied, connection, logins: [] };
    });
  }

  async function installedDetail(item: LibraryItem, signal: AbortSignal): Promise<StoreItemDetail> {
    const connector = item.kind === "connector" ? await library.findConnector({ name: item.name }) : null;
    return {
      ...installedItem(item, await presentEntry(item, signal)),
      contains: item.contains,
      unapplied: item.unapplied,
      connection: connector && connectionText(connector),
      logins: item.login === null ? await loginsOfBundle(item) : [item.login],
    };
  }

  /** The logins of the connectors an installed agent brought. */
  async function loginsOfBundle(item: LibraryItem): Promise<string[]> {
    const connectors = await Promise.all(item.contains.connectors.map((name) => library.findConnector({ name })));
    return connectors
      .filter((connector) => connector !== null && connector.signIn.type !== "none")
      .map((connector) => loginId("connector", connector!.name));
  }

  async function install(request: Request): Promise<Response> {
    const asked = itemIdentity(await readBody(request));
    const catalogue = catalogueOf(asked);
    if (!catalogue) throw unknownItem();
    const limit = AbortSignal.timeout(DOWNLOAD_LIMIT_MS);
    const item = await withDownload(catalogue, asked.entry, limit, ({ content, origin }) => library.install(content, origin));
    return Response.json(await installedDetail(item, AbortSignal.timeout(UPDATE_CHECK_LIMIT_MS)));
  }

  async function addConnector(request: Request): Promise<Response> {
    const { url: address, name } = await readBody(request);
    const isNameValid = name === undefined || name === null || typeof name === "string";
    if (typeof address !== "string" || !isNameValid) {
      throw new EngineError("invalid_input", "A connector needs its address, and its name must be a text.");
    }
    const connector = await connectorAt({ url: address, name: name ?? undefined });
    const origin = {
      catalogue: ADDRESS_CATALOGUE,
      entry: address.trim(),
      version: createHash("sha256").update(JSON.stringify(connector)).digest("hex"),
      label: ADDRESS_LABEL,
      url: null,
    };
    const item = await library.install({ kind: "connector", connector }, origin);
    return Response.json(await installedDetail(item, AbortSignal.timeout(UPDATE_CHECK_LIMIT_MS)));
  }

  async function remove(_request: Request, url: URL): Promise<Response> {
    await library.remove(decodeURIComponent(url.pathname.slice(ITEMS_PATH.length + 1)));
    return new Response(null, { status: 204 });
  }

  const routes: { path: RegExp; method: string; handler: Handler }[] = [
    { path: /^\/library\/items$/, method: "GET", handler: list },
    { path: /^\/library\/items\/[^/]+$/, method: "DELETE", handler: remove },
    { path: /^\/library\/item$/, method: "GET", handler: read },
    { path: /^\/library\/install$/, method: "POST", handler: install },
    { path: /^\/library\/connectors$/, method: "POST", handler: addConnector },
  ];

  return {
    async handle(request, url) {
      const route = routes.find(({ path }) => path.test(url.pathname));
      if (!route) return undefined;
      if (route.method !== request.method) return refusal(405, `The store does not answer ${request.method} here.`);
      try {
        return await route.handler(request, url);
      } catch (error) {
        if (request.signal.aborted) return refusal(CLIENT_CLOSED_REQUEST, "The client went away.");
        return failure(error, `${request.method} ${url.pathname}`);
      }
    },
  };
}

// Reading the request and answering its failure

function itemKind(value: unknown): LibraryItemKind {
  if (typeof value === "string" && ITEM_KINDS.includes(value)) return value as LibraryItemKind;
  throw new EngineError("invalid_input", `The kind of a store item is one of ${ITEM_KINDS.join(", ")}.`);
}

function itemIdentity({ kind, catalogue, entry }: Record<string, unknown>): ItemIdentity {
  if (typeof catalogue !== "string" || typeof entry !== "string") {
    throw new EngineError("invalid_input", "A store item is named by its kind, catalogue and entry.");
  }
  return { kind: itemKind(kind), catalogue, entry };
}

async function readBody(request: Request): Promise<Record<string, unknown>> {
  return asRecord(await request.json().catch(() => undefined));
}

/** Ends a read when its client goes away or it takes too long. */
function readLimit(request: Request): AbortSignal {
  return AbortSignal.any([request.signal, AbortSignal.timeout(DOWNLOAD_LIMIT_MS)]);
}

function unknownItem(): EngineError {
  return new EngineError("not_found", "The store does not have this item (any more).");
}

function refusal(status: number, error: string): Response {
  return Response.json({ error }, { status });
}

function failure(error: unknown, route: string): Response {
  const isTimeout = error instanceof DOMException && error.name === "TimeoutError";
  if (isTimeout) return refusal(503, "The source took too long to answer. Try again later.");
  if (error instanceof EngineError) {
    if (error.code === "invalid_input") return refusal(400, error.message);
    if (error.code === "not_found") return refusal(404, error.message);
    if (error.code === "unavailable") return refusal(503, error.message);
  }
  console.error(`genai-host: ${route} failed`, error);
  return refusal(500, "The store failed unexpectedly. The log of genai-host says why.");
}

// Reading the sources

async function readSources<Result>(sources: { label: string; read: () => Promise<Result[]> }[]): Promise<SourcesRead<Result>> {
  const answers = await Promise.allSettled(sources.map(({ read }) => read()));
  const failedLabels = answers.flatMap((answer, index) => {
    if (answer.status === "fulfilled") return [];
    const { label } = sources[index]!;
    console.warn(`genai-host: the store's source ${label} could not be read: ${String(answer.reason)}`);
    return [label];
  });
  return { results: answers.flatMap((answer) => (answer.status === "fulfilled" ? answer.value : [])), failedLabels };
}

/** What `use` makes of the downloaded entry; the download is deleted either way. */
async function withDownload<Result>(
  catalogue: Catalogue,
  entry: string,
  signal: AbortSignal,
  use: (loaded: LoadedContent) => Promise<Result>,
): Promise<Result> {
  const loaded = await loadedWithin(catalogue, entry, signal);
  try {
    return await use(loaded);
  } finally {
    await loaded.release();
  }
}

/** A download that `signal` ended rejects with its reason, however the catalogue words it. */
async function loadedWithin(catalogue: Catalogue, entry: string, signal: AbortSignal): Promise<LoadedContent> {
  try {
    return await catalogue.load(entry, signal);
  } catch (error) {
    signal.throwIfAborted();
    throw error;
  }
}

// Joining what the sources say

type EntryIdentity = { kind: LibraryItemKind; origin: Pick<CatalogueEntry["origin"], "catalogue" | "entry"> };

function isInstalledFrom(item: LibraryItem, { kind, origin }: EntryIdentity): boolean {
  return item.kind === kind && item.origin.catalogue === origin.catalogue && item.origin.entry === origin.entry;
}

function uniqueEntries(entries: CatalogueEntry[]): CatalogueEntry[] {
  const byIdentity = new Map<string, CatalogueEntry>();
  for (const entry of entries) {
    const identity = JSON.stringify([entry.origin.catalogue, entry.origin.entry]);
    if (!byIdentity.has(identity)) byIdentity.set(identity, entry);
  }
  return [...byIdentity.values()];
}

/**
 * Of a location several catalogues list, the entries of one: the catalogue it is installed from, else the first.
 * Entries of one catalogue may share a location, as plugins that differ only in their chosen files.
 */
function withoutRepeatedLocations(entries: CatalogueEntry[], installed: LibraryItem[]): CatalogueEntry[] {
  const catalogueByLocation = new Map<string, string>();
  const installedEntries = entries.filter((entry) => installed.some((item) => isInstalledFrom(item, entry)));
  for (const { location, origin } of [...installedEntries, ...entries]) {
    if (location !== null && !catalogueByLocation.has(location)) catalogueByLocation.set(location, origin.catalogue);
  }
  return entries.filter(({ location, origin }) => location === null || catalogueByLocation.get(location) === origin.catalogue);
}

function listedEntry(entry: CatalogueEntry, installed: LibraryItem[]): Listed {
  const item = installed.find((candidate) => isInstalledFrom(candidate, entry));
  return { item: item ? installedItem(item, entry) : availableItem(entry), catalogueEntry: entry };
}

function availableItem({ kind, name, description, origin, group }: CatalogueEntry): StoreItem {
  const { catalogue, entry, label, url } = origin;
  return { kind, catalogue, entry, name, description, source: label, group, url, state: "available", installedId: null };
}

function installedItem(item: LibraryItem, catalogueEntry: CatalogueEntry | null): StoreItem {
  const { id, kind, name, description, origin } = item;
  const { catalogue, entry, label, url, version } = origin;
  const hasUpdate = catalogueEntry !== null && catalogueEntry.origin.version !== version;
  const state = hasUpdate ? "update_available" : "installed";
  const group = catalogueEntry?.group ?? null;
  return { kind, catalogue, entry, name, description, source: label, group, url, state, installedId: id };
}

function ownItem(id: string, { name, description }: { name: string; description: string }): StoreItem {
  return {
    kind: "agent",
    catalogue: OWN_CATALOGUE,
    entry: id,
    name,
    description,
    source: OWN_LABEL,
    group: null,
    url: null,
    state: "installed",
    installedId: null,
  };
}

function detailWithoutContent(item: StoreItem): StoreItemDetail {
  return { ...item, contains: { skills: [], connectors: [] }, unapplied: [], connection: null, logins: [] };
}

function connectionText({ connection }: Connector): string {
  return connection.type === "http" ? connection.url : [connection.command, ...connection.args].join(" ");
}

// Order and pages

/** Those that hold `query`, matches in the name first; then the owner's own, then by name. */
function sortedMatches(listed: Listed[], query: string): StoreItem[] {
  const needle = query.toLowerCase();
  const holdsNeedle = (text: string | null | undefined) => text?.toLowerCase().includes(needle) ?? false;
  const ranked = listed.map(({ item, catalogueEntry }) => ({
    item,
    isNameMatch: [item.name, catalogueEntry?.name].some(holdsNeedle),
    isOtherMatch: [item.description, catalogueEntry?.description, item.group, item.source].some(holdsNeedle),
  }));
  const isOwn = ({ catalogue }: StoreItem) => catalogue === OWN_CATALOGUE;
  return ranked
    .filter(({ isNameMatch, isOtherMatch }) => isNameMatch || isOtherMatch)
    .sort(
      (left, right) =>
        Number(right.isNameMatch) - Number(left.isNameMatch) ||
        Number(isOwn(right.item)) - Number(isOwn(left.item)) ||
        left.item.name.localeCompare(right.item.name),
    )
    .map(({ item }) => item);
}

/** `cursor`: the position the page starts at. */
function pageOf(items: StoreItem[], cursor = "0"): Pick<StoreItemPage, "items" | "nextCursor"> {
  if (!/^\d+$/.test(cursor)) throw new EngineError("invalid_input", "This page of the store does not exist.");
  const start = Number(cursor);
  const end = start + PAGE_SIZE;
  return { items: items.slice(start, end), nextCursor: end < items.length ? String(end) : null };
}
