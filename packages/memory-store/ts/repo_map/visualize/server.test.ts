/** Tests of the viewer's server: its route table, the repositories by name, reads at request time, kept snapshots, the port retry and stop(). */
import { afterEach, expect, spyOn, test } from "bun:test";
import { rmSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { connect, type AddressInfo } from "node:net";
import { readMapViews, readNote, resolveStore, writeNote, writeOverview, type KnownRepository } from "../index.ts";
import { cleanUpTestWorld, commitAll, createCommittedRepository, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import * as snapshotModule from "../notes/snapshot.ts";
import { summarizeGraph } from "./client-lib.ts";
import { loadRepositories, loadSummary } from "./client/data.ts";
import { readMapGraph } from "./graph.ts";
import { startViewer, type Viewer } from "./server.ts";
import type { FileNode, MapGraph, NodePage, SearchIndex, ViewerAssets } from "./types.ts";

const ASSETS: ViewerAssets = {
  page: "<p>served</p>",
  staticPage: "<p>static</p>",
  clientJs: "client();",
  stylesCss: "body {}",
  vendor: { "lib.min.js": "lib();", "LICENSE.lib.txt": "licence" },
};

const runningViewers: Viewer[] = [];
const blockingServers: Server[] = [];

afterEach(async () => {
  await Promise.all(runningViewers.splice(0).map((viewer) => viewer.stop()));
  await Promise.all(blockingServers.splice(0).map((server) => new Promise((resolve) => server.close(resolve))));
  cleanUpTestWorld();
});

/** A committed repository with two files, recorded under `name` in `root`; answer its checkout. */
async function createRecordedRepository(root: string, name: string, extraFile = "src/b.ts"): Promise<string> {
  const { repositoryDir } = createCommittedRepository({
    "src/a.ts": 'import { b } from "./b";\n',
    [extraFile]: "export const b = 1;\n",
  });
  await resolveStore(repositoryDir, { store: name, root });
  return repositoryDir;
}

/** A free port: listen on 0 and close again. */
async function freePort(): Promise<number> {
  const server = createServer();
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  await new Promise((resolve) => server.close(resolve));
  return port;
}

async function occupyPort(port: number): Promise<void> {
  const server = createServer();
  blockingServers.push(server);
  await new Promise<void>((resolve) => server.listen(port, "127.0.0.1", resolve));
}

async function startTestViewer(root: string, preferredPort?: number): Promise<Viewer> {
  const port = preferredPort ?? (await freePort());
  const viewer = await startViewer({ port, assets: ASSETS, root });
  runningViewers.push(viewer);
  return viewer;
}

function portOf(viewer: Viewer): number {
  return Number(new URL(viewer.url).port);
}

/** The status code and raw body (chunk framing included) of `request` sent verbatim to the viewer on `port`. */
function rawResponse(port: number, request: string): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const socket = connect(port, "127.0.0.1", () => socket.write(request));
    let response = "";
    socket.on("data", (chunk) => (response += chunk.toString()));
    socket.on("end", () => resolve({ status: Number(response.split(" ")[1]), body: response.split("\r\n\r\n")[1] ?? "" }));
    socket.on("error", reject);
  });
}

/** The status code for `requestTarget` sent verbatim, as fetch would normalise `..` and encodings away. */
async function rawStatus(port: number, requestTarget: string, hostHeader = `127.0.0.1:${port}`): Promise<number> {
  const request = `GET ${requestTarget} HTTP/1.1\r\nHost: ${hostHeader}\r\nConnection: close\r\n\r\n`;
  return (await rawResponse(port, request)).status;
}

function graphUrl(viewer: Viewer, name: string): URL {
  return new URL(`api/graph?repository=${encodeURIComponent(name)}`, viewer.url);
}

async function fetchGraph(viewer: Viewer, name: string): Promise<MapGraph> {
  const response = await fetch(graphUrl(viewer, name));
  expect(response.status).toBe(200);
  return response.json() as Promise<MapGraph>;
}

async function fetchRepositories(viewer: Viewer): Promise<KnownRepository[]> {
  return (await fetch(new URL("api/repositories", viewer.url))).json() as Promise<KnownRepository[]>;
}

function fileNode(graph: MapGraph, path: string): FileNode {
  const node = graph.nodes.find((candidate) => candidate.id === path);
  if (node?.kind !== "file") throw new Error(`no file node ${path}`);
  return node;
}

test("a started viewer answers each route with its body and content type", async () => {
  const root = createTemporaryDirectory();
  const repositoryDir = await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);

  const expectedRoutes = [
    { url: "", body: ASSETS.page, contentType: "text/html" },
    { url: "index.html", body: ASSETS.page, contentType: "text/html" },
    { url: "client.js", body: ASSETS.clientJs, contentType: "text/javascript" },
    { url: "styles.css", body: ASSETS.stylesCss, contentType: "text/css" },
    { url: "vendor/lib.min.js", body: "lib();", contentType: "text/javascript" },
    { url: "vendor/LICENSE.lib.txt", body: "licence", contentType: "text/plain" },
  ];
  for (const { url, body, contentType } of expectedRoutes) {
    const response = await fetch(new URL(url, viewer.url));
    expect({ url, status: response.status, body: await response.text() }).toEqual({ url, status: 200, body });
    expect(response.headers.get("content-type")).toStartWith(contentType);
  }
  const repositoriesResponse = await fetch(new URL("api/repositories", viewer.url));
  expect(repositoriesResponse.headers.get("content-type")).toStartWith("application/json");
  expect(await repositoriesResponse.json()).toEqual([{ name: "alpha", checkoutDir: repositoryDir, isAvailable: true }]);
  const graphResponse = await fetch(graphUrl(viewer, "alpha"));
  expect(graphResponse.headers.get("content-type")).toStartWith("application/json");
  expect(await graphResponse.json()).toEqual(await readMapGraph(repositoryDir, { store: "alpha", root }));
  expect(viewer.url).toStartWith("http://127.0.0.1:");
});

test("every path outside the route table is 404, /events included", async () => {
  const viewer = await startTestViewer(createTemporaryDirectory());

  const unknownTargets = [
    "/events",
    "/vendor/missing.js",
    "/vendor/../client.js",
    "/vendor/%2e%2e/client.js",
    "/vendor/..%2fclient.js",
    "/../../etc/passwd",
    "/src/a.ts",
    "/vendor/",
    "//client.js",
    "/api/graph/alpha",
  ];
  for (const target of unknownTargets) {
    expect({ target, status: await rawStatus(portOf(viewer), target) }).toEqual({ target, status: 404 });
  }
});

test("two recorded repositories are both listed and each answers its own document by name", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  const betaDir = await createRecordedRepository(root, "beta", "src/beta-only.ts");
  const viewer = await startTestViewer(root);

  expect(await fetchRepositories(viewer)).toEqual([
    { name: "alpha", checkoutDir: alphaDir, isAvailable: true },
    { name: "beta", checkoutDir: betaDir, isAvailable: true },
  ]);
  expect(await fetchGraph(viewer, "alpha")).toEqual(await readMapGraph(alphaDir, { store: "alpha", root }));
  const betaGraph = await fetchGraph(viewer, "beta");
  expect(betaGraph.repository).toBe("beta");
  expect(fileNode(betaGraph, "src/beta-only.ts").path).toBe("src/beta-only.ts");
});

test("the summary of a repository holds the counts its graph gives, and the start page's load requests no graph", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  await writeNoteOfB(alphaDir, root, "The constant b.");
  await createRecordedRepository(root, "beta");
  const viewer = await startTestViewer(root);
  const expectedSummaries = [
    summarizeGraph(await fetchGraph(viewer, "alpha")),
    summarizeGraph(await fetchGraph(viewer, "beta")),
  ];
  // The page requests relative to its own URL, which only a browser resolves
  const realFetch = globalThis.fetch;
  const requests: string[] = [];
  const pageFetch = spyOn(globalThis, "fetch").mockImplementation((async (path: string, init?: RequestInit) => {
    const url = new URL(path, viewer.url);
    const response = await realFetch(url, init);
    requests.push(`${url.pathname} ${response.status}`);
    return response;
  }) as typeof fetch);
  const loadStartPage = async () => {
    const repositories = await loadRepositories();
    return Promise.all(repositories.map((repository) => loadSummary(repository.name)));
  };

  try {
    expect(await loadStartPage()).toEqual(expectedSummaries);
    expect(requests.splice(0).sort()).toEqual(["/api/repositories 200", "/api/summary 200", "/api/summary 200"]);

    expect(await loadStartPage()).toEqual(expectedSummaries);
    expect(requests.splice(0).sort()).toEqual(["/api/repositories 200", "/api/summary 304", "/api/summary 304"]);

    await writeNoteOfB(alphaDir, root, "The constant b.", "");
    await writeRepositoryFile(alphaDir, "src/b.ts", "export const b = 2;\n");
    const [alphaSummary] = await loadStartPage();
    expect(alphaSummary!.fileCountByState.stale).toBe(1);
  } finally {
    pageFetch.mockRestore();
  }
});

test("a missing parameter, an unknown name, a path-shaped name and an unavailable repository are 404", async () => {
  const root = createTemporaryDirectory();
  await createRecordedRepository(root, "alpha");
  const goneDir = await createRecordedRepository(root, "gone");
  rmSync(goneDir, { recursive: true, force: true });
  const viewer = await startTestViewer(root);

  const refusedTargets = [
    "/api/graph",
    "/api/graph?x=alpha",
    "/api/graph?repository=missing",
    "/api/graph?repository=..",
    "/api/graph?repository=../alpha",
    `/api/graph?repository=${encodeURIComponent(root)}`,
    "/api/graph?repository=%2Falpha",
    "/api/graph?repository=alpha%2F..%2Falpha",
    "/api/graph?repository=gone",
  ];
  for (const target of refusedTargets) {
    expect({ target, status: await rawStatus(portOf(viewer), target) }).toEqual({ target, status: 404 });
  }
  const goneResponse = await fetch(graphUrl(viewer, "gone"));
  expect(goneResponse.headers.get("content-type")).toStartWith("text/plain");
  expect(await goneResponse.text()).toContain(goneDir);
});

test("a store that fails to read is 500 for its repository while another still answers", async () => {
  const root = createTemporaryDirectory();
  const brokenDir = createRepository();
  writeRepositoryFile(brokenDir, "src/a.ts", "export const a = 1;\n");
  commitAll(brokenDir, "initial");
  const { directory } = await resolveStore(brokenDir, { store: "broken", root });
  writeRepositoryFile(directory, "overviews.jsonl", "not json\n");
  await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);

  const brokenResponse = await fetch(graphUrl(viewer, "broken"));

  expect(brokenResponse.status).toBe(500);
  expect(brokenResponse.headers.get("content-type")).toStartWith("text/plain");
  expect((await fetchGraph(viewer, "alpha")).repository).toBe("alpha");
});

test("a note written and a repository recorded after the start show in the next answers", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);
  expect(fileNode(await fetchGraph(viewer, "alpha"), "src/b.ts").state).toBe("unexplored");

  const { contentHash } = await readNote(alphaDir, "src/b.ts", { store: "alpha", root });
  await writeNote({
    repositoryDir: alphaDir,
    store: "alpha",
    root,
    path: "src/b.ts",
    contentHash: contentHash!,
    author: { role: "coder", id: "c-1" },
    summary: "The constant b.",
    description: "",
    consumes: [],
    provides: [],
  });
  const notedNode = fileNode(await fetchGraph(viewer, "alpha"), "src/b.ts");
  expect({ summary: notedNode.summary, state: notedNode.state }).toEqual({ summary: "The constant b.", state: "current" });

  await createRecordedRepository(root, "beta");
  expect((await fetchRepositories(viewer)).map((repository) => repository.name)).toEqual(["alpha", "beta"]);
  expect((await fetchGraph(viewer, "beta")).repository).toBe("beta");
});

test("a poll naming the current revision is answered unchanged until a note of the repository changes", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);
  const revision = (await fetch(graphUrl(viewer, "alpha"))).headers.get("etag")!;
  const poll = () => fetch(graphUrl(viewer, "alpha"), { headers: { "if-none-match": revision } });

  const unchanged = await poll();
  expect({ status: unchanged.status, body: await unchanged.text() }).toEqual({ status: 304, body: "" });

  await writeNoteOfB(alphaDir, root, "The constant b.");
  const changed = await poll();
  expect(changed.status).toBe(200);
  expect(changed.headers.get("etag")).not.toBe(revision);
  expect(fileNode((await changed.json()) as MapGraph, "src/b.ts").summary).toBe("The constant b.");
});

test("a poll after an edit of only a note's description gets the graph with a new views hash", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  await writeNoteOfB(alphaDir, root, "The constant b.");
  const viewer = await startTestViewer(root);
  const first = await fetch(graphUrl(viewer, "alpha"));
  const revision = first.headers.get("etag")!;
  const { viewsHash } = (await first.json()) as MapGraph;

  await writeNoteOfB(alphaDir, root, "The constant b.", "Holds the constant b.");
  const changed = await fetch(graphUrl(viewer, "alpha"), { headers: { "if-none-match": revision } });

  expect(changed.status).toBe(200);
  expect(((await changed.json()) as MapGraph).viewsHash).not.toBe(viewsHash);
});

async function fetchPage(viewer: Viewer, name: string, nodeId: string): Promise<NodePage> {
  const response = await fetch(new URL(`api/page?repository=${encodeURIComponent(name)}&node=${encodeURIComponent(nodeId)}`, viewer.url));
  expect(response.status).toBe(200);
  expect(response.headers.get("content-type")).toStartWith("application/json");
  return response.json() as Promise<NodePage>;
}

async function writeNoteOfB(repositoryDir: string, root: string, summary: string, description = "Holds b."): Promise<void> {
  const { contentHash } = await readNote(repositoryDir, "src/b.ts", { store: "alpha", root });
  await writeNote({
    repositoryDir,
    store: "alpha",
    root,
    path: "src/b.ts",
    contentHash: contentHash!,
    author: { role: "coder", id: "c-1" },
    summary,
    description,
    consumes: [],
    provides: [],
  });
}

test("/api/page answers the full view of a file, a directory and the root", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);
  const options = { store: "alpha", root };

  const [fileView] = await readMapViews(alphaDir, { files: ["src/b.ts"], detail: "full" }, options);
  const [directoryView, rootView] = await readMapViews(alphaDir, { directories: ["src", ""], detail: "full" }, options);

  const filePage = await fetchPage(viewer, "alpha", "src/b.ts");
  expect(filePage).toEqual(fileView as NodePage);
  expect(filePage).toHaveProperty("full");
  expect(await fetchPage(viewer, "alpha", "src/")).toEqual(directoryView as NodePage);
  expect(await fetchPage(viewer, "alpha", "/")).toEqual(rootView as NodePage);
});

test("/api/page and /api/search-index refuse a missing parameter, an unknown repository and an unknown node with 404", async () => {
  const root = createTemporaryDirectory();
  await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);

  const refusedTargets = [
    "/api/page",
    "/api/page?repository=alpha",
    "/api/page?node=src%2Fb.ts",
    "/api/page?repository=missing&node=src%2Fb.ts",
    "/api/page?repository=alpha&node=src%2Fmissing.ts",
    "/api/page?repository=alpha&node=missing%2F",
    "/api/page?repository=alpha&node=src",
    "/api/page?repository=alpha&node=..%2F..%2Fetc%2Fpasswd",
    "/api/search-index",
    "/api/search-index?repository=missing",
  ];
  for (const target of refusedTargets) {
    expect({ target, status: await rawStatus(portOf(viewer), target) }).toEqual({ target, status: 404 });
  }
});

test("a refused Host is 403 on the new routes and reads nothing, where the read would fail with 500", async () => {
  const root = createTemporaryDirectory();
  const brokenDir = await createRecordedRepository(root, "broken");
  const { directory } = await resolveStore(brokenDir, { store: "broken", root });
  writeRepositoryFile(directory, "overviews.jsonl", "not json\n");
  const viewer = await startTestViewer(root);
  const port = portOf(viewer);

  for (const target of ["/api/page?repository=broken&node=%2F", "/api/search-index?repository=broken"]) {
    expect({ target, status: await rawStatus(port, target) }).toEqual({ target, status: 500 });
    expect({ target, status: await rawStatus(port, target, `evil.example:${port}`) }).toEqual({ target, status: 403 });
  }
});

test("/api/search-index answers one entry per graph node, sorted by id", async () => {
  const root = createTemporaryDirectory();
  await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);

  const response = await fetch(new URL("api/search-index?repository=alpha", viewer.url));
  const index = (await response.json()) as SearchIndex;

  expect(response.status).toBe(200);
  expect(index.repository).toBe("alpha");
  const graph = await fetchGraph(viewer, "alpha");
  expect(index.entries.map(({ id, summary }) => ({ id, summary }))).toEqual(graph.nodes.map(({ id, summary }) => ({ id, summary })));
  expect(index.entries.map((entry) => entry.id)).toEqual(["/", "src/", "src/a.ts", "src/b.ts"]);
});

test("a note written after the start shows in the next page and search index", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);
  expect((await fetchPage(viewer, "alpha", "src/b.ts")).summary).toBeNull();

  await writeNoteOfB(alphaDir, root, "The constant b.");

  expect((await fetchPage(viewer, "alpha", "src/b.ts")).summary).toBe("The constant b.");
  const index = (await (await fetch(new URL("api/search-index?repository=alpha", viewer.url))).json()) as SearchIndex;
  expect(index.entries.find((entry) => entry.id === "src/b.ts")).toMatchObject({ summary: "The constant b.", text: expect.stringContaining("Holds b.") });
});

test("a page asked again of an unchanged repository is answered without a read; a note or file change shows in the next", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);
  const repositoryReads = spyOn(snapshotModule, "readRepository");
  const expectedPage = async (): Promise<NodePage> => {
    const [fileView] = await readMapViews(alphaDir, { files: ["src/b.ts"], detail: "full" }, { store: "alpha", root });
    return fileView as NodePage;
  };

  try {
    const firstPage = await fetchPage(viewer, "alpha", "src/b.ts");
    const secondPage = await fetchPage(viewer, "alpha", "src/b.ts");
    await fetchPage(viewer, "alpha", "src/");
    expect(repositoryReads).toHaveBeenCalledTimes(1);
    expect(secondPage).toEqual(firstPage);
    expect(secondPage).toEqual(await expectedPage());

    await writeNoteOfB(alphaDir, root, "The constant b.");
    expect((await fetchPage(viewer, "alpha", "src/b.ts")).summary).toBe("The constant b.");

    writeRepositoryFile(alphaDir, "src/b.ts", "export const b = 2;\n");
    const changedPage = await fetchPage(viewer, "alpha", "src/b.ts");
    expect(changedPage).toEqual(await expectedPage());
    expect(changedPage).toMatchObject({ status: { state: "stale" } });
  } finally {
    repositoryReads.mockRestore();
  }
});

test("a graph asked again of an unchanged repository equals the first without a read; a file, note or overview change shows in the next", async () => {
  const root = createTemporaryDirectory();
  const alphaDir = await createRecordedRepository(root, "alpha");
  const options = { store: "alpha", root };
  const viewer = await startTestViewer(root);
  const repositoryReads = spyOn(snapshotModule, "readRepository");

  try {
    const firstGraph = await fetchGraph(viewer, "alpha");
    expect(await fetchGraph(viewer, "alpha")).toEqual(firstGraph);
    expect(repositoryReads).toHaveBeenCalledTimes(1);

    await writeNoteOfB(alphaDir, root, "The constant b.");
    const notedGraph = await fetchGraph(viewer, "alpha");
    expect(fileNode(notedGraph, "src/b.ts")).toMatchObject({ summary: "The constant b.", state: "current" });

    const changedSource = "export const b = 1;\nexport const c = 2;\n";
    writeRepositoryFile(alphaDir, "src/b.ts", changedSource);
    const changedGraph = await fetchGraph(viewer, "alpha");
    expect(fileNode(changedGraph, "src/b.ts")).toMatchObject({ state: "stale", bytes: changedSource.length });

    const author = { role: "coder", id: "c-1" } as const;
    await writeOverview({ repositoryDir: alphaDir, ...options, directory: "src", base: null, author, text: "The sources." });
    const describedGraph = await fetchGraph(viewer, "alpha");
    expect(describedGraph.nodes.find((node) => node.id === "src/")?.summary).toBe("The sources.");
    expect(describedGraph).toEqual(await readMapGraph(alphaDir, options));
  } finally {
    repositoryReads.mockRestore();
  }
});

test("concurrent page requests of one repository share one read", async () => {
  const root = createTemporaryDirectory();
  await createRecordedRepository(root, "alpha");
  const viewer = await startTestViewer(root);
  const repositoryReads = spyOn(snapshotModule, "readRepository");

  try {
    await Promise.all(["/", "src/", "src/a.ts", "src/b.ts"].map((nodeId) => fetchPage(viewer, "alpha", nodeId)));
    expect(repositoryReads).toHaveBeenCalledTimes(1);
  } finally {
    repositoryReads.mockRestore();
  }
});

test("a taken preferred port gives a viewer on a later port", async () => {
  const preferredPort = await freePort();
  await occupyPort(preferredPort);

  const viewer = await startTestViewer(createTemporaryDirectory(), preferredPort);

  expect(portOf(viewer)).toBeGreaterThan(preferredPort);
  expect((await fetch(new URL("client.js", viewer.url))).status).toBe(200);
});

test("after stop() the port is free", async () => {
  const viewer = await startViewer({ port: await freePort(), assets: ASSETS, root: createTemporaryDirectory() });

  await viewer.stop();

  await occupyPort(portOf(viewer));
});

test("a loopback viewer answers its own and the loopback host names and refuses any other Host with 403", async () => {
  const viewer = await startTestViewer(createTemporaryDirectory());
  const port = portOf(viewer);

  const expectedStatuses = [
    { hostHeader: `127.0.0.1:${port}`, status: 200 },
    { hostHeader: `localhost:${port}`, status: 200 },
    { hostHeader: `[::1]:${port}`, status: 200 },
    { hostHeader: "127.0.0.1", status: 403 },
    { hostHeader: `127.0.0.1:${port + 1}`, status: 403 },
    { hostHeader: `evil.example:${port}`, status: 403 },
    { hostHeader: `192.168.1.5:${port}`, status: 403 },
    { hostHeader: `user@127.0.0.1:${port}`, status: 403 },
  ];
  for (const { hostHeader, status } of expectedStatuses) {
    expect({ hostHeader, status: await rawStatus(port, "/api/repositories", hostHeader) }).toEqual({ hostHeader, status });
  }
  const refused = await rawResponse(port, `GET / HTTP/1.1\r\nHost: evil.example:${port}\r\nConnection: close\r\n\r\n`);
  expect(refused.body).toContain("Forbidden");
});

test("a request without a Host header is 403", async () => {
  const viewer = await startTestViewer(createTemporaryDirectory());

  const response = await rawResponse(portOf(viewer), "GET / HTTP/1.0\r\n\r\n");

  expect(response.status).toBe(403);
});

test("a viewer bound to ::1 prints a bracketed URL that answers", async () => {
  const viewer = await startViewer({ port: await freePort(), host: "::1", assets: ASSETS, root: createTemporaryDirectory() });
  runningViewers.push(viewer);

  expect(viewer.url).toMatch(/^http:\/\/\[::1\]:\d+\/$/);
  expect((await fetch(viewer.url)).status).toBe(200);
});

const PROXY_HOST = "backend.tail8cc40f.ts.net";

test("with allowedHosts an allowed name is answered with any port or none and in any letter case", async () => {
  const root = createTemporaryDirectory();
  const viewer = await startViewer({ port: await freePort(), assets: ASSETS, root, allowedHosts: [PROXY_HOST, "other.example"] });
  runningViewers.push(viewer);
  const port = portOf(viewer);

  const expectedStatuses = [
    { hostHeader: PROXY_HOST, status: 200 },
    { hostHeader: `${PROXY_HOST}:443`, status: 200 },
    { hostHeader: `${PROXY_HOST}:${port}`, status: 200 },
    { hostHeader: PROXY_HOST.toUpperCase(), status: 200 },
    { hostHeader: "OTHER.example:8443", status: 200 },
    { hostHeader: `127.0.0.1:${port}`, status: 200 },
    { hostHeader: `localhost:${port}`, status: 200 },
    { hostHeader: `[::1]:${port}`, status: 200 },
    { hostHeader: "evil.example", status: 403 },
    { hostHeader: `sub.${PROXY_HOST}`, status: 403 },
    { hostHeader: `user@${PROXY_HOST}`, status: 403 },
    { hostHeader: "127.0.0.1", status: 403 },
  ];
  for (const requestTarget of ["/", "/api/repositories"]) {
    for (const { hostHeader, status } of expectedStatuses) {
      const actualStatus = await rawStatus(port, requestTarget, hostHeader);
      expect({ requestTarget, hostHeader, status: actualStatus }).toEqual({ requestTarget, hostHeader, status });
    }
  }
  expect((await rawResponse(port, "GET / HTTP/1.0\r\n\r\n")).status).toBe(403);
});

test.each(["", `${PROXY_HOST}:443`, `https://${PROXY_HOST}`, `${PROXY_HOST}/`, `user@${PROXY_HOST}`, `*.ts.net`, "[::1]", `${PROXY_HOST}.`, ` ${PROXY_HOST}`, "a..b"])(
  "allowed host %p rejects before binding",
  async (entry) => {
    const port = await freePort();
    const start = startViewer({ port, assets: ASSETS, root: createTemporaryDirectory(), allowedHosts: [PROXY_HOST, entry] });

    await expect(start).rejects.toThrow(`"${entry}"`);
    await occupyPort(port);
  },
);

/** An address of TEST-NET-1 (RFC 5737), assigned to no machine. */
const UNBINDABLE_ADDRESS = "192.0.2.1";

test.each(["example.com", "1.2.3", "fe80::1%lo", UNBINDABLE_ADDRESS])("host %p rejects before serving", async (host) => {
  const start = startViewer({ port: await freePort(), host, assets: ASSETS, root: createTemporaryDirectory() });

  await expect(start).rejects.toThrow(host);
});
