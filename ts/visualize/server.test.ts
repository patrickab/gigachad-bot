/** Tests of the viewer's server: its route table, the port retry, the reload stream on changes, a failing first read and stop(). */
import { afterEach, expect, test } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { connect, type AddressInfo } from "node:net";
import { join } from "node:path";
import { readNote, writeNote } from "../index.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { readMapGraph } from "./graph.ts";
import { startViewer, type Viewer } from "./server.ts";
import type { FileNode, MapGraph, ViewerAssets } from "./types.ts";

const ASSETS: ViewerAssets = {
  page: "<p>served</p>",
  staticPage: "<p>static</p>",
  clientJs: "client();",
  stylesCss: "body {}",
  vendor: { "lib.min.js": "lib();", "LICENSE.lib.txt": "licence" },
};
const POLL_INTERVAL_MS = 10;
const STORE = "repo";

const runningViewers: Viewer[] = [];
const blockingServers: Server[] = [];

afterEach(async () => {
  await Promise.all(runningViewers.splice(0).map((viewer) => viewer.stop()));
  await Promise.all(blockingServers.splice(0).map((server) => new Promise((resolve) => server.close(resolve))));
  cleanUpTestWorld();
});

interface World { repositoryDir: string; storeOptions: { store: string; root: string } }

function createWorld(): World {
  const repositoryDir = createRepository();
  writeRepositoryFile(repositoryDir, "src/a.ts", 'import { b } from "./b";\n');
  writeRepositoryFile(repositoryDir, "src/b.ts", "export const b = 1;\n");
  commitAll(repositoryDir, "initial");
  return { repositoryDir, storeOptions: { store: STORE, root: createTemporaryDirectory() } };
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

async function startTestViewer(world: World, preferredPort?: number): Promise<Viewer> {
  const port = preferredPort ?? (await freePort());
  const viewer = await startViewer({ ...world, port, assets: ASSETS, pollIntervalMs: POLL_INTERVAL_MS });
  runningViewers.push(viewer);
  return viewer;
}

function portOf(viewer: Viewer): number {
  return Number(new URL(viewer.url).port);
}

/** The status code for `requestTarget` sent verbatim, as fetch would normalise `..` and encodings away. */
function rawStatus(port: number, requestTarget: string): Promise<number> {
  return new Promise((resolve, reject) => {
    const socket = connect(port, "127.0.0.1", () => {
      socket.write(`GET ${requestTarget} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n`);
    });
    let response = "";
    socket.on("data", (chunk) => (response += chunk.toString()));
    socket.on("end", () => resolve(Number(response.split(" ")[1])));
    socket.on("error", reject);
  });
}

async function fetchGraph(viewer: Viewer): Promise<MapGraph> {
  return (await fetch(new URL("api/graph", viewer.url))).json() as Promise<MapGraph>;
}

/** An open /events stream that waits for its next event. */
async function openEventStream(viewer: Viewer): Promise<{ nextEvent(): Promise<string | null> }> {
  const response = await fetch(new URL("events", viewer.url));
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffered = "";
  return {
    /** The next event's name, or null when the stream ended. */
    async nextEvent(): Promise<string | null> {
      for (;;) {
        const match = /event: (\w+)\n/.exec(buffered);
        if (match) {
          buffered = buffered.slice(match.index + match[0].length);
          return match[1]!;
        }
        const { done, value } = await reader.read();
        if (done) return null;
        buffered += decoder.decode(value, { stream: true });
      }
    },
  };
}

function fileNode(graph: MapGraph, path: string): FileNode {
  const node = graph.nodes.find((candidate) => candidate.id === path);
  if (node?.kind !== "file") throw new Error(`no file node ${path}`);
  return node;
}

test("a started viewer answers each route with its body and content type", async () => {
  const world = createWorld();
  const viewer = await startTestViewer(world);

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
  const graphResponse = await fetch(new URL("api/graph", viewer.url));
  expect(graphResponse.headers.get("content-type")).toStartWith("application/json");
  expect(await graphResponse.json()).toEqual(await readMapGraph(world.repositoryDir, world.storeOptions));
  expect(viewer.url).toStartWith("http://127.0.0.1:");
});

test("every URL outside the route table is 404", async () => {
  const viewer = await startTestViewer(createWorld());

  const unknownTargets = [
    "/vendor/missing.js",
    "/vendor/../client.js",
    "/vendor/%2e%2e/client.js",
    "/vendor/..%2fclient.js",
    "/../../etc/passwd",
    "/client.js?v=1",
    "/api/graph?x",
    "/src/a.ts",
    "/vendor/",
    "//client.js",
  ];
  for (const target of unknownTargets) {
    expect({ target, status: await rawStatus(portOf(viewer), target) }).toEqual({ target, status: 404 });
  }
});

test("a taken preferred port gives a viewer on a later port", async () => {
  const preferredPort = await freePort();
  await occupyPort(preferredPort);

  const viewer = await startTestViewer(createWorld(), preferredPort);

  expect(portOf(viewer)).toBeGreaterThan(preferredPort);
  expect((await fetch(new URL("client.js", viewer.url))).status).toBe(200);
});

test("an open event stream gets reload after a note is written and after a tracked file changes", async () => {
  const world = createWorld();
  const viewer = await startTestViewer(world);
  const events = await openEventStream(viewer);

  const { contentHash } = await readNote(world.repositoryDir, "src/b.ts", world.storeOptions);
  await writeNote({
    repositoryDir: world.repositoryDir,
    ...world.storeOptions,
    path: "src/b.ts",
    contentHash: contentHash!,
    author: { role: "coder", id: "c-1" },
    summary: "The constant b.",
    description: "",
    consumes: [],
    provides: [],
  });
  expect(await events.nextEvent()).toBe("reload");
  const notedGraph = await fetchGraph(viewer);
  expect(fileNode(notedGraph, "src/b.ts").summary).toBe("The constant b.");
  expect(fileNode(notedGraph, "src/b.ts").state).toBe("current");

  writeRepositoryFile(world.repositoryDir, "src/b.ts", "export const b = 2;\n");
  expect(await events.nextEvent()).toBe("reload");
  expect(fileNode(await fetchGraph(viewer), "src/b.ts").state).toBe("stale");
});

test("a store that fails to read at the start rejects startViewer", async () => {
  const world = createWorld();
  const storeDirectory = join(world.storeOptions.root, STORE);
  mkdirSync(storeDirectory, { recursive: true });
  writeFileSync(join(storeDirectory, "overviews.jsonl"), "not json\n");

  await expect(startTestViewer(world)).rejects.toThrow();
});

test("after stop() the event stream has ended and the port is free", async () => {
  const viewer = await startViewer({ ...createWorld(), port: await freePort(), assets: ASSETS, pollIntervalMs: POLL_INTERVAL_MS });
  const events = await openEventStream(viewer);

  await viewer.stop();

  expect(await events.nextEvent()).toBeNull();
  await occupyPort(portOf(viewer));
});
