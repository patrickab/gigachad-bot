/**
 * Tests of the viewer command `repo-map [<name>|<path>]` with its own store root.
 * - A serving case runs it as a process, except where the browser launch is stubbed: there it runs in this process
 */
import { afterEach, expect, spyOn, test } from "bun:test";
import * as childProcess from "node:child_process";
import { chmodSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { connect } from "node:net";
import { basename, join } from "node:path";
import { listRepositories, resolveStore, type KnownRepository } from "../index.ts";
import { cleanUpTestWorld, createCommittedRepository, createTemporaryDirectory } from "../module-map/test-support.ts";
import type { MapGraph, StaticDocument } from "../visualize/types.ts";
import { CLI_PATH, runCommandInProcess, type CommandRun } from "./test-support.ts";

afterEach(cleanUpTestWorld);

const STATIC_SCRIPT_PREFIX = "window.REPO_MAP_STATIC = ";
const EXIT_SUCCESS = 0;
const EXIT_FAILURE = 1;
const EXIT_USAGE = 2;
/** A port no other test of the suite prefers; the server moves to a following one when it is taken. */
const TEST_PORT = "47321";

/** A committed repository with two files. */
function createTestRepository(): string {
  return createCommittedRepository({
    "README.md": "# Readme\n",
    "ts/a.ts": "/** Alpha module. */\nexport const a = 1;\n",
  }).repositoryDir;
}

/** A committed repository recorded under `root`, answering its store name. */
async function createKnownRepository(root: string): Promise<{ repository: string; name: string }> {
  const repository = createTestRepository();
  const { store } = await resolveStore(repository, { root });
  return { repository, name: store };
}

function commandEnvironment(root: string): Record<string, string | undefined> {
  return { ...process.env, MEMORY_STORE_ROOT: root };
}

function runCommand(args: readonly string[], cwd: string, root: string): Promise<CommandRun> {
  return runCommandInProcess(args, cwd, { MEMORY_STORE_ROOT: root });
}

/** The StaticDocument a static copy in `outputDir` holds. */
function readStaticDocument(outputDir: string): StaticDocument {
  const staticScript = readFileSync(join(outputDir, "graph.js"), "utf8");
  expect(staticScript.startsWith(STATIC_SCRIPT_PREFIX)).toBe(true);
  return JSON.parse(staticScript.slice(STATIC_SCRIPT_PREFIX.length).trimEnd().replace(/;$/, "")) as StaticDocument;
}

function isProcessAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

/** The first line of `stream`, read until its newline. */
async function readFirstLine(stream: ReadableStream<Uint8Array>): Promise<string> {
  const decoder = new TextDecoder();
  let text = "";
  for await (const chunk of stream) {
    text += decoder.decode(chunk, { stream: true });
    if (text.includes("\n")) break;
  }
  return text.split("\n")[0]!;
}

/**
 * Run the server with `args` in `cwd`, hand its printed URL to `inspect`, then stop it with SIGINT and expect exit 0.
 * `environment` replaces the command's environment, e.g. to let it open a browser.
 */
async function withServer(
  args: readonly string[],
  cwd: string,
  root: string,
  inspect: (url: string) => Promise<void>,
  environment?: Record<string, string | undefined>,
): Promise<void> {
  const openArgs = environment === undefined ? ["--no-open"] : [];
  const command = Bun.spawn(["bun", CLI_PATH, ...args, ...openArgs, "--port", TEST_PORT], {
    cwd,
    env: environment ?? commandEnvironment(root),
    stdout: "pipe",
    stderr: "pipe",
  });
  try {
    await inspect(await readFirstLine(command.stdout));
  } finally {
    command.kill("SIGINT");
  }
  expect(await command.exited).toBe(EXIT_SUCCESS);
  expect(isProcessAlive(command.pid)).toBe(false);
}

/** Expect `url` to open on `name` and the server to answer that repository's graph by name. */
async function expectServesRepository(url: string, name: string): Promise<void> {
  expect(url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/#\/.+$/);
  expect(new URL(url).hash).toBe(`#/${encodeURIComponent(name)}`);
  const page = await fetch(url);
  expect(page.status).toBe(200);
  expect(await page.text()).toContain("./client.js");
  const graphUrl = new URL(`api/graph?repository=${encodeURIComponent(name)}`, url);
  const graph = (await (await fetch(graphUrl)).json()) as MapGraph;
  expect(graph.repository).toBe(name);
  expect(graph.nodes.map((node) => node.id)).toContain("ts/a.ts");
}

test("a known name given from another working directory serves that repository and exits 0 after SIGINT", async () => {
  const root = createTemporaryDirectory();
  const { name } = await createKnownRepository(root);

  await withServer([name], createTemporaryDirectory(), root, (url) => expectServesRepository(url, name));
});

test("a checkout path serves its repository and leaves it listed", async () => {
  const root = createTemporaryDirectory();
  const repository = createTestRepository();
  const name = basename(repository);

  await withServer([repository], createTemporaryDirectory(), root, (url) => expectServesRepository(url, name));

  const repositories = await listRepositories({ root });
  expect(repositories.map((known) => known.name)).toEqual([name]);
});

test("no argument prints the start page's URL and the server lists the known repositories", async () => {
  const root = createTemporaryDirectory();
  const first = await createKnownRepository(root);
  const second = await createKnownRepository(root);
  const expectedRepositories = await listRepositories({ root });

  await withServer([], createTemporaryDirectory(), root, async (url) => {
    expect(url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/$/);
    const repositories = (await (await fetch(new URL("api/repositories", url))).json()) as KnownRepository[];
    expect(repositories).toEqual(expectedRepositories);
    expect(repositories.map((known) => known.name).sort()).toEqual([first.name, second.name].sort());
  });
});

test("a known name wins over a directory of the same name in the working directory", async () => {
  const root = createTemporaryDirectory();
  const { name } = await createKnownRepository(root);
  const workingDirectory = createTemporaryDirectory();
  // Taken as a directory, this one (no git checkout) would fail
  mkdirSync(join(workingDirectory, name));
  const outputDir = join(createTemporaryDirectory(), "copy");

  const result = await runCommand([name, "--export", outputDir], workingDirectory, root);

  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(readStaticDocument(outputDir).openRepository).toBe(name);
});

test("an unknown argument exits 1 naming the argument and every known name, with nothing on stdout", async () => {
  const root = createTemporaryDirectory();
  const first = await createKnownRepository(root);
  const second = await createKnownRepository(root);

  const result = await runCommand(["no-such-repository", "--no-open"], createTemporaryDirectory(), root);

  expect(result.exitCode).toBe(EXIT_FAILURE);
  expect(result.stdout).toBe("");
  expect(result.stderr).toStartWith("repo-map: ");
  for (const expectedText of ["no-such-repository", first.name, second.name]) expect(result.stderr).toContain(expectedText);
});

test("a known repository whose checkout is gone exits 1 naming its last path", async () => {
  const root = createTemporaryDirectory();
  const { repository, name } = await createKnownRepository(root);
  rmSync(repository, { recursive: true, force: true });

  const result = await runCommand([name, "--no-open"], createTemporaryDirectory(), root);

  expect(result.exitCode).toBe(EXIT_FAILURE);
  expect(result.stdout).toBe("");
  expect(result.stderr).toContain(repository);
});

test("--export with a name writes a copy of that one repository that opens on it, prints its index.html and exits 0", async () => {
  const root = createTemporaryDirectory();
  const { name } = await createKnownRepository(root);
  await createKnownRepository(root);
  const outputDir = join(createTemporaryDirectory(), "copy");

  const result = await runCommand([name, "--export", outputDir], createTemporaryDirectory(), root);

  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toBe(`${join(outputDir, "index.html")}\n`);
  const document = readStaticDocument(outputDir);
  expect(document.openRepository).toBe(name);
  expect(document.repositories.map((known) => known.name)).toEqual([name]);
  expect(Object.keys(document.graphs)).toEqual([name]);
  expect(document.graphs[name]!.nodes.map((node) => node.id)).toEqual(["/", "README.md", "ts/", "ts/a.ts"]);
  expect(readFileSync(join(outputDir, "index.html"), "utf8")).toContain("./graph.js");
});

test("--export without an argument writes a copy of every known repository with a graph per available one", async () => {
  const root = createTemporaryDirectory();
  const available = await createKnownRepository(root);
  const gone = await createKnownRepository(root);
  rmSync(gone.repository, { recursive: true, force: true });
  const outputDir = join(createTemporaryDirectory(), "copy");

  const result = await runCommand(["--export", outputDir], createTemporaryDirectory(), root);

  expect(result.exitCode).toBe(EXIT_SUCCESS);
  const document = readStaticDocument(outputDir);
  expect(document.openRepository).toBeNull();
  expect(document.repositories).toEqual(await listRepositories({ root }));
  expect(document.repositories.map((known) => known.name).sort()).toEqual([available.name, gone.name].sort());
  expect(Object.keys(document.graphs)).toEqual([available.name]);
});

test.each([
  { name: "an unknown flag", args: ["--watch"] },
  { name: "--port without a value", args: ["--port"] },
  { name: "--export without a value", args: ["--export"] },
  { name: "--host without a value", args: ["--host"] },
  { name: "--allow-host without a value", args: ["--allow-host"] },
  { name: "--allow-host followed by a flag", args: ["--allow-host", "--port", "4321"] },
  { name: "--allow-host with a port", args: ["--allow-host", "proxy.example:443"] },
  { name: "--allow-host with a scheme", args: ["--allow-host", "https://proxy.example"] },
  { name: "a port below 1024", args: ["--port", "1023"] },
  { name: "a port above 65535", args: ["--port", "65536"] },
  { name: "a port that is no integer", args: ["--port", "4321.5"] },
  { name: "two repository arguments", args: [".", "."] },
])("$name exits 2 with usage on stderr", async ({ args }) => {
  const result = await runCommand([...args, "--no-open"], createTemporaryDirectory(), createTemporaryDirectory());

  expect(result.exitCode).toBe(EXIT_USAGE);
  expect(result.stderr).toStartWith("usage: repo-map [<name>|<path>]");
  expect(result.stdout).toBe("");
});

test("--host with a value that is no IP address exits 1 with the reason, before serving", async () => {
  const result = await runCommand(["--host", "example.com", "--no-open"], createTemporaryDirectory(), createTemporaryDirectory());

  expect(result.exitCode).toBe(EXIT_FAILURE);
  expect(result.stdout).toBe("");
  expect(result.stderr).toStartWith("repo-map: ");
  expect(result.stderr).toContain("example.com");
});

/** The status of GET / sent to the server at `url` with `hostHeader` as its Host header. */
function statusForHost(url: string, hostHeader: string): Promise<number> {
  const { hostname, port } = new URL(url);
  return new Promise((resolve, reject) => {
    const socket = connect(Number(port), hostname, () =>
      socket.write(`GET / HTTP/1.1\r\nHost: ${hostHeader}\r\nConnection: close\r\n\r\n`),
    );
    let response = "";
    socket.on("data", (chunk) => (response += chunk.toString()));
    socket.on("end", () => resolve(Number(response.split(" ")[1])));
    socket.on("error", reject);
  });
}

test("--allow-host given twice serves both names, refuses others and keeps printing the bound URL", async () => {
  const root = createTemporaryDirectory();
  const args = ["--allow-host", "first.example", "--allow-host", "second.tail.ts.net"];

  await withServer(args, createTemporaryDirectory(), root, async (url) => {
    expect(url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/$/);
    expect(await statusForHost(url, "first.example")).toBe(200);
    expect(await statusForHost(url, "second.tail.ts.net:443")).toBe(200);
    expect(await statusForHost(url, "third.example")).toBe(403);
  });
});

test("--allow-host is ignored with --export", async () => {
  const root = createTemporaryDirectory();
  const { name } = await createKnownRepository(root);
  const outputDir = join(createTemporaryDirectory(), "copy");

  const result = await runCommand([name, "--allow-host", "proxy.example", "--export", outputDir], createTemporaryDirectory(), root);

  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toBe(`${join(outputDir, "index.html")}\n`);
  expect(readStaticDocument(outputDir).openRepository).toBe(name);
});

/** A directory with fake browser launchers that record the URL they get in `marker`; put first on PATH. */
function createFakeBrowserLaunchers(marker: string): string {
  const directory = createTemporaryDirectory();
  for (const launcher of ["xdg-open", "open"]) {
    const path = join(directory, launcher);
    writeFileSync(path, `#!/bin/sh\nprintf '%s' "$1" > '${marker}'\n`);
    chmodSync(path, 0o755);
  }
  return directory;
}

/** The command's environment with the fake launchers first on PATH and no SSH session unless `sshEnvironment` sets one. */
function browserEnvironment(root: string, marker: string, sshEnvironment: Record<string, string>): Record<string, string | undefined> {
  const path = `${createFakeBrowserLaunchers(marker)}:${process.env.PATH}`;
  return { ...commandEnvironment(root), PATH: path, SSH_CONNECTION: undefined, SSH_TTY: undefined, ...sshEnvironment };
}

async function untilFileExists(path: string): Promise<void> {
  while (!existsSync(path)) await Bun.sleep(10);
}

test("outside an SSH session the printed URL is opened in the browser", async () => {
  const root = createTemporaryDirectory();
  const marker = join(createTemporaryDirectory(), "opened-url");

  await withServer([], createTemporaryDirectory(), root, async (url) => {
    await untilFileExists(marker);
    expect(readFileSync(marker, "utf8")).toBe(url);
  }, browserEnvironment(root, marker, {}));
});

/** Serve on `host` in this process, outside an SSH session, and stop at once; launchedUrls: what a browser was started with. */
async function serveBriefly(host: string): Promise<{ result: CommandRun; launchedUrls: string[] }> {
  const { SSH_CONNECTION, SSH_TTY } = process.env;
  delete process.env.SSH_CONNECTION;
  delete process.env.SSH_TTY;
  const launcher = { on: () => launcher, unref: () => {} };
  const spawnSpy = spyOn(childProcess, "spawn").mockImplementation((() => launcher) as never);
  // The command listens for signals before it serves; one received by then stops it only after its output and launch
  const stopOnceListening = (event: string | symbol): void => {
    if (event === "SIGTERM") queueMicrotask(() => process.emit("SIGTERM"));
  };
  process.on("newListener", stopOnceListening);
  try {
    const result = await runCommand(["--host", host, "--port", TEST_PORT], createTemporaryDirectory(), createTemporaryDirectory());
    const launchedUrls = spawnSpy.mock.calls.map((call) => (call[1] as string[]).at(-1)!);
    return { result, launchedUrls };
  } finally {
    process.off("newListener", stopOnceListening);
    spawnSpy.mockRestore();
    if (SSH_CONNECTION !== undefined) process.env.SSH_CONNECTION = SSH_CONNECTION;
    if (SSH_TTY !== undefined) process.env.SSH_TTY = SSH_TTY;
  }
}

test("a loopback --host prints the URL alone and opens it in the browser", async () => {
  const { result, launchedUrls } = await serveBriefly("127.0.0.1");

  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/\n$/);
  expect(launchedUrls).toEqual([result.stdout.trimEnd()]);
});

test("a --host other than loopback warns that every machine can read the map and opens no browser", async () => {
  const { result, launchedUrls } = await serveBriefly("0.0.0.0");

  expect(result.exitCode).toBe(EXIT_SUCCESS);
  const [warning, url] = result.stdout.split("\n");
  expect(warning).toContain("readable by every machine that can reach 0.0.0.0");
  expect(url).toMatch(/^http:\/\/0\.0\.0\.0:\d+\/$/);
  expect(launchedUrls).toEqual([]);
});

test("with SSH_CONNECTION set no browser is opened and the URL is printed", async () => {
  const root = createTemporaryDirectory();
  const marker = join(createTemporaryDirectory(), "opened-url");

  await withServer([], createTemporaryDirectory(), root, async (url) => {
    expect(url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/$/);
  }, browserEnvironment(root, marker, { SSH_CONNECTION: "10.0.0.2 50000 10.0.0.1 22" }));

  expect(existsSync(marker)).toBe(false);
});
