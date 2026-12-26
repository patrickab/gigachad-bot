/**
 * The store's routes (contract library-http) over HTTP, on a real library and the owner's agent files in a temp folder.
 * Fake: the catalogues, which stand for repositories and a registry on the network, and an MCP server on loopback.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import type { Catalogue, CatalogueEntry, SearchedCatalogue, WholeCatalogue } from "agent-catalogues";
import { EngineError, openLibrary, ownAgentSource, type Connector, type Engine, type LibraryItemKind } from "harness-bridge";
import { libraryDirectory } from "../src/engine/agents.ts";
import { createEngineBridge } from "../src/engine/index.ts";
import { createLibraryRoutes, type StoreItem, type StoreItemDetail, type StoreItemPage } from "../src/library.ts";
import { startServer } from "../src/server.ts";

const TOKENS = { full: "full-token", gateway: "gateway-token" };
const NOTION: Connector = {
  name: "notion",
  label: "Notion",
  description: "Pages",
  connection: { type: "http", url: "https://mcp.notion.example/mcp" },
  signIn: { type: "key", header: "Authorization", prefix: "Bearer " },
};

type Offer = { entry: string; name?: string; description?: string; group?: string; location?: string; version?: string };
type FakeCatalogue<Kind extends Catalogue> = Kind & { offers: Offer[]; isDown: boolean };

let folder: string;
let downloads: string[];
let stops: (() => void)[];

beforeEach(() => {
  folder = mkdtempSync(join(tmpdir(), "library-routes-"));
  downloads = [];
  stops = [];
});

afterEach(() => {
  stops.forEach((stop) => stop());
  rmSync(folder, { recursive: true, force: true });
});

function file(path: string, text: string): void {
  mkdirSync(dirname(join(folder, path)), { recursive: true });
  writeFileSync(join(folder, path), text);
}

/** Write the entry's content as a download; an entry `broken` lacks what the library needs. */
function download(kind: LibraryItemKind, entry: string): string {
  const name = `downloads/${downloads.length}/${entry}`;
  downloads.push(join(folder, name));
  mkdirSync(join(folder, name), { recursive: true });
  if (entry === "broken") return join(folder, name);
  if (kind === "skill") file(`${name}/SKILL.md`, `---\nname: ${entry}\ndescription: Skill ${entry}\n---\n`);
  if (kind === "agent") {
    file(`${name}/.claude-plugin/plugin.json`, JSON.stringify({ name: entry, description: `Agent ${entry}` }));
    file(`${name}/agents/${entry}.md`, `---\nname: ${entry}\ndescription: Does it\ncolor: red\n---\nDo the work.`);
    file(`${name}/.mcp.json`, JSON.stringify({ mcpServers: { notion: { type: "http", url: "https://mcp.notion.example/mcp" } } }));
  }
  return join(folder, name);
}

function catalogueBase(id: string, kind: LibraryItemKind, offers: Offer[]) {
  const base = {
    id,
    kind,
    label: `acme/${id}`,
    offers,
    isDown: false,
    /** Throws while the source is down. */
    present(): CatalogueEntry[] {
      if (base.isDown) throw new EngineError("unavailable", `acme/${id} does not answer`);
      return base.offers.map(({ entry, name = entry, description = "", group = null, location = null, version = "1" }) => {
        const origin = { catalogue: id, entry, version, label: base.label, url: null };
        return { kind, name, description, origin, group, location };
      });
    },
    find: async (entry: string) => base.present().find(({ origin }) => origin.entry === entry) ?? null,
    async load(entry: string) {
      const found = await base.find(entry);
      if (!found) throw new EngineError("not_found", `No ${entry}`);
      const path = download(kind, entry);
      const content = kind === "connector" ? { kind, connector: NOTION } : { kind, path };
      return { content, origin: found.origin, release: async () => rmSync(path, { recursive: true }) };
    },
  };
  return base;
}

function whole(id: string, kind: LibraryItemKind, offers: Offer[]): FakeCatalogue<WholeCatalogue> {
  const base = catalogueBase(id, kind, offers);
  return Object.assign(base, { entries: async () => base.present() });
}

/** Answers one entry a page. */
function searched(id: string, kind: LibraryItemKind, offers: Offer[]): FakeCatalogue<SearchedCatalogue> {
  const base = catalogueBase(id, kind, offers);
  return Object.assign(base, {
    async search({ query, cursor = "at-0" }: { query: string; cursor?: string }) {
      const hits = base.present().filter(({ name }) => name.includes(query));
      const position = Number(cursor.slice("at-".length));
      const isLast = position + 1 >= hits.length;
      return { entries: hits.slice(position, position + 1), nextCursor: isLast ? null : `at-${position + 1}` };
    },
  });
}

function store(...catalogues: Catalogue[]) {
  const library = openLibrary({ directory: join(folder, "library") });
  const agentsDirectory = join(folder, "agents");
  const engine = createEngineBridge({
    connect: async () => ({ harnesses: async () => [] }) as unknown as Engine,
    agentsDirectory,
    promptsDirectory: join(folder, "prompts"),
    skillLibrary: join(folder, "skills"),
    installed: library,
    globalPlaceFile: null,
    pinnedModel: undefined,
  });
  const libraryRoutes = createLibraryRoutes({ library, catalogues, ownAgents: ownAgentSource({ directory: agentsDirectory }) });
  const health = { ok: true, piVersion: "0" } as const;
  const server = startServer({ hostname: "127.0.0.1", port: 0, tokens: TOKENS, health, engine, libraryRoutes });
  stops.push(() => void server.stop(true));

  async function call<Body = { error: string }>(method: string, path: string, body?: object) {
    const init = { method, headers: { authorization: `Bearer ${TOKENS.full}` }, body: body && JSON.stringify(body) };
    const response = await fetch(`http://127.0.0.1:${server.port}${path}`, init);
    const text = await response.text();
    return { status: response.status, body: (text ? JSON.parse(text) : null) as Body };
  }
  async function page(parameters: Record<string, string>): Promise<StoreItemPage> {
    const { status, body } = await call<StoreItemPage>("GET", `/library/items?${new URLSearchParams(parameters)}`);
    expect(status).toBe(200);
    return body;
  }
  async function install(kind: LibraryItemKind, catalogue: string, entry: string): Promise<StoreItemDetail> {
    const { status, body } = await call<StoreItemDetail>("POST", "/library/install", { kind, catalogue, entry });
    expect(status).toBe(200);
    return body;
  }
  return { call, page, install };
}

const summary = ({ catalogue, name, state }: StoreItem) => `${catalogue}/${name} ${state}`;
const names = ({ items }: StoreItemPage) => items.map(({ name }) => name);

test("the list joins own agents, installed items and catalogues, each identity once", async () => {
  file("agents/zoe.md", "---\nname: Zoe\ndescription: Mine\n---\nHelp.");
  const first = whole("first", "agent", [{ entry: "beta" }, { entry: "beta" }, { entry: "alpha" }]);
  const { page, install } = store(first, whole("skills", "skill", [{ entry: "pdf" }]));
  await install("agent", "first", "beta");

  const { items, nextCursor, notice } = await page({ kind: "agent" });

  expect(items.map(summary)).toEqual(["own/Zoe installed", "first/alpha available", "first/beta installed"]);
  expect([nextCursor, notice]).toEqual([null, null]);
  expect(items[0]).toMatchObject({ entry: "own:zoe", source: "Your own", installedId: null });
  expect((await page({ kind: "agent", source: "installed" })).items.map(summary)).toEqual(["first/beta installed"]);
  expect((await page({ kind: "agent", source: "own" })).items.map(summary)).toEqual(["own/Zoe installed"]);
});

test("of two catalogues' entries at one location the first is shown, unless the other is installed", async () => {
  const location = "github.com/acme/pdf";
  const { page, install } = store(
    whole("first", "skill", [{ entry: "pdf", location }]),
    whole("second", "skill", [{ entry: "pdf", location }, { entry: "pdf-forms", location }]),
  );
  expect((await page({ kind: "skill" })).items.map(summary)).toEqual(["first/pdf available"]);

  await install("skill", "second", "pdf");
  const items = (await page({ kind: "skill" })).items.map(summary);
  expect(items).toEqual(["second/pdf installed", "second/pdf-forms available"]);
});

test("an installed item stays listed when its catalogue lost it or fails", async () => {
  const catalogue = whole("first", "skill", [{ entry: "pdf" }]);
  const { page, install } = store(catalogue);
  await install("skill", "first", "pdf");

  catalogue.offers = [];
  expect((await page({ kind: "skill" })).items.map(summary)).toEqual(["first/pdf installed"]);

  catalogue.isDown = true;
  for (const source of [undefined, "installed", "first"]) {
    const { items } = await page({ kind: "skill", ...(source && { source }) });
    expect(items.map(summary)).toEqual(["first/pdf installed"]);
  }
});

test("an item opens although its catalogue's find still repeats a failure that a download replaces", async () => {
  const registry = searched("registry", "connector", [{ entry: "notion" }]);
  const { find, load } = registry;
  let isFailureRepeated = true;
  registry.find = async (entry) => {
    if (isFailureRepeated) throw new EngineError("unavailable", "the registry did not answer");
    return find(entry);
  };
  registry.load = async (entry) => {
    isFailureRepeated = false;
    return load(entry);
  };
  const { call } = store(registry);

  const { status } = await call("GET", "/library/item?kind=connector&catalogue=registry&entry=notion");

  expect(status).toBe(200);
});

test("a failing source gives a notice beside the others' items, all failing 503", async () => {
  const down = whole("down", "skill", [{ entry: "lost" }]);
  const up = whole("up", "skill", [{ entry: "pdf" }]);
  const { page, call } = store(down, up);
  down.isDown = true;
  const { items, notice } = await page({ kind: "skill" });
  expect(items.map(summary)).toEqual(["up/pdf available"]);
  expect(notice).toContain("acme/down");
  expect(notice).not.toContain("acme/up");

  up.isDown = true;
  const refused = await call("GET", "/library/items?kind=skill");
  expect(refused.status).toBe(503);
  expect(refused.body.error).toContain("acme/up");
});

test("the pages of a list hold every item once, in order", async () => {
  const offers = Array.from({ length: 120 }, (_, index) => ({ entry: `skill-${String(index).padStart(3, "0")}` }));
  const { page } = store(whole("first", "skill", offers.toReversed()));
  const pages = [await page({ kind: "skill" })];
  while (pages.at(-1)!.nextCursor !== null) pages.push(await page({ kind: "skill", cursor: pages.at(-1)!.nextCursor! }));

  expect(pages.map(({ items }) => items.length)).toEqual([50, 50, 20]);
  expect(pages.flatMap(names)).toEqual(offers.map(({ entry }) => entry));
});

test("a query puts matches in the name before those in description, group and source", async () => {
  const offers = [
    { entry: "a", name: "Alpha", description: "Reads a PDF" },
    { entry: "b", name: "Beta", group: "pdf-tools" },
    { entry: "c", name: "Chart" },
    { entry: "p", name: "Pdf forms" },
  ];
  const { page } = store(whole("first", "skill", offers));
  expect(names(await page({ kind: "skill", query: " pdf " }))).toEqual(["Pdf forms", "Alpha", "Beta"]);
  expect(names(await page({ kind: "skill", query: "ACME" }))).toEqual(["Alpha", "Beta", "Chart", "Pdf forms"]);
});

test("an installed item is still found by the name its catalogue shows", async () => {
  const { page, install } = store(whole("first", "skill", [{ entry: "pdf", name: "Portable documents" }]));
  await install("skill", "first", "pdf");
  expect(names(await page({ kind: "skill", query: "portable" }))).toEqual(["pdf"]);
});

test("a searched catalogue is reached by its id only and keeps its order and cursor", async () => {
  const registry = searched("registry", "skill", [{ entry: "z-one" }, { entry: "a-one" }]);
  const { page, install } = store(registry);
  expect((await page({ kind: "skill" })).items).toEqual([]);

  await install("skill", "registry", "a-one");
  const first = await page({ kind: "skill", source: "registry", query: "one" });
  expect(first.items.map(summary)).toEqual(["registry/z-one available"]);
  const second = await page({ kind: "skill", source: "registry", query: "one", cursor: first.nextCursor! });
  expect(second.items.map(summary)).toEqual(["registry/a-one installed"]);

  registry.offers = [{ entry: "a-one", version: "2" }];
  expect((await page({ kind: "skill" })).items.map(summary)).toEqual(["registry/a-one update_available"]);
});

test("an update keeps the id, and removal brings the item back as available", async () => {
  const catalogue = whole("first", "skill", [{ entry: "pdf" }]);
  const { page, install, call } = store(catalogue);
  const installed = await install("skill", "first", "pdf");
  catalogue.offers = [{ entry: "pdf", version: "2" }];
  const listed = (await page({ kind: "skill" })).items;
  expect(listed).toMatchObject([{ state: "update_available", installedId: installed.installedId }]);

  const updated = await install("skill", "first", "pdf");
  expect(updated).toMatchObject({ state: "installed", installedId: installed.installedId });

  const removed = await call("DELETE", `/library/items/${installed.installedId}`);
  expect(removed).toEqual({ status: 204, body: null as never });
  expect((await page({ kind: "skill" })).items).toMatchObject([{ state: "available", installedId: null }]);
});

test("an installed agent can be chosen for a thread, and its detail names its connector's login", async () => {
  const { install, call } = store(whole("first", "agent", [{ entry: "scribe" }]));
  const path = "/library/item?kind=agent&catalogue=first&entry=scribe";
  const before = await call<StoreItemDetail>("GET", path);
  expect(before.body).toMatchObject({ state: "available", contains: { connectors: ["notion"] }, logins: [] });
  expect(before.body.unapplied.map(({ field }) => field)).toContain("color");

  const installed = await install("agent", "first", "scribe");
  expect(installed).toMatchObject({ state: "installed", contains: { connectors: ["notion"] }, logins: ["connector:notion"] });
  expect((await call<StoreItemDetail>("GET", path)).body).toEqual(installed);
  const agents = await call<{ name: string; source: string }[]>("GET", "/engine/agents");
  expect(agents.body).toMatchObject([{ name: "scribe", source: "library" }]);
  expect(downloads.filter((path) => existsSync(path))).toEqual([]);
});

test("a connector is added by its address", async () => {
  const mcpServer = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch: ({ url }) => {
      const isMcp = new URL(url).pathname === "/mcp";
      return isMcp
        ? new Response(null, { status: 401, headers: { "www-authenticate": "Bearer" } })
        : new Response(null, { status: 404 });
    },
  });
  stops.push(() => void mcpServer.stop(true));
  const url = `http://127.0.0.1:${mcpServer.port}/mcp`;
  const { call, page } = store();

  const added = await call<StoreItemDetail>("POST", "/library/connectors", { url, name: "local" });
  expect(added.status).toBe(200);
  expect(added.body).toMatchObject({
    catalogue: "address",
    entry: url,
    name: "local",
    source: "Added by address",
    state: "installed",
    connection: url,
    logins: ["connector:local"],
  });
  expect((await page({ kind: "connector" })).items.map(summary)).toEqual(["address/local installed"]);
});

test("the download is released after a failed install", async () => {
  const { call, page } = store(whole("first", "skill", [{ entry: "broken" }]));
  const failed = await call("POST", "/library/install", { kind: "skill", catalogue: "first", entry: "broken" });
  expect(failed.status).toBeGreaterThanOrEqual(400);
  expect(failed.body.error).not.toBe("");
  expect(downloads).toHaveLength(1);
  expect(existsSync(downloads[0]!)).toBe(false);
  expect((await page({ kind: "skill", source: "installed" })).items).toEqual([]);
});

test("refusals answer their status and a sentence", async () => {
  const down = searched("down", "connector", []);
  down.isDown = true;
  const { call } = store(whole("first", "skill", [{ entry: "pdf" }]), down);
  const cases: [status: number, method: string, path: string, body?: object][] = [
    [400, "GET", "/library/items"],
    [400, "GET", "/library/items?kind=plugin"],
    [400, "GET", "/library/items?kind=skill&source=unknown"],
    [400, "GET", "/library/items?kind=skill&cursor=x"],
    [400, "GET", "/library/item?kind=skill"],
    [400, "POST", "/library/connectors", { url: "ftp://files.example" }],
    [400, "POST", "/library/connectors", {}],
    [404, "GET", "/library/item?kind=skill&catalogue=first&entry=unknown"],
    [404, "GET", "/library/item?kind=agent&catalogue=own&entry=own:unknown"],
    [404, "POST", "/library/install", { kind: "skill", catalogue: "first", entry: "unknown" }],
    [404, "POST", "/library/install", { kind: "skill", catalogue: "unknown", entry: "pdf" }],
    [404, "DELETE", "/library/items/unknown"],
    [405, "POST", "/library/items"],
    [503, "GET", "/library/items?kind=connector&source=down"],
    [503, "POST", "/library/install", { kind: "connector", catalogue: "down", entry: "x" }],
  ];
  for (const [status, method, path, body] of cases) {
    const refused = await call(method, path, body);
    expect([method, path, refused.status]).toEqual([method, path, status]);
    expect(refused.body.error).toBeString();
  }
});

test("a preview's library lies in its own state folder", () => {
  const ownLibrary = "/preview/tools/library";
  const reviewPreview = libraryDirectory("mistral/some-model", undefined, "/preview/tools");
  const livePreview = libraryDirectory(undefined, "/preview/own-threads.json", "/preview/tools");

  expect(reviewPreview).toBe(ownLibrary);
  expect(livePreview).toBe(ownLibrary);
  expect(libraryDirectory(undefined, undefined, "/state/tools")).toBeUndefined();
});
