/** Tests of `repo-map visualize` run as a process: the static copy, usage errors, a failure, and the server until SIGINT. */
import { afterEach, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import type { MapGraph } from "../visualize/types.ts";

afterEach(cleanUpTestWorld);

const CLI_PATH = join(import.meta.dir, "..", "cli.ts");
const GRAPH_SCRIPT_PREFIX = "window.REPO_MAP_GRAPH = ";
const EXIT_SUCCESS = 0;
const EXIT_FAILURE = 1;
const EXIT_USAGE = 2;
/** A port no other test of the suite prefers; the server moves to a following one when it is taken. */
const TEST_PORT = "47321";

interface World { repository: string; root: string }

/** A committed repository with two files, plus an empty store root. */
function createWorld(): World {
  const repository = createRepository();
  writeRepositoryFile(repository, "README.md", "# Readme\n");
  writeRepositoryFile(repository, "ts/a.ts", "/** Alpha module. */\nexport const a = 1;\n");
  commitAll(repository, "initial");
  return { repository, root: createTemporaryDirectory() };
}

function commandEnvironment(root: string): Record<string, string | undefined> {
  return { ...process.env, MEMORY_STORE_ROOT: root };
}

function runCommand(args: readonly string[], cwd: string, root: string): { exitCode: number; stdout: string; stderr: string } {
  const result = Bun.spawnSync(["bun", CLI_PATH, "visualize", ...args], { cwd, env: commandEnvironment(root) });
  return { exitCode: result.exitCode, stdout: result.stdout.toString(), stderr: result.stderr.toString() };
}

function isProcessAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

test("--export writes a copy whose graph.js holds the repository's nodes, prints its index.html and exits 0", () => {
  const { repository, root } = createWorld();
  const outputDir = join(createTemporaryDirectory(), "copy");

  const result = runCommand(["--export", outputDir, "--port", TEST_PORT], repository, root);

  expect(result.exitCode).toBe(EXIT_SUCCESS);
  expect(result.stdout).toBe(`${join(outputDir, "index.html")}\n`);
  const graphScript = readFileSync(join(outputDir, "graph.js"), "utf8");
  expect(graphScript.startsWith(GRAPH_SCRIPT_PREFIX)).toBe(true);
  const graph = JSON.parse(graphScript.slice(GRAPH_SCRIPT_PREFIX.length).trimEnd().replace(/;$/, "")) as MapGraph;
  expect(graph.nodes.map((node) => node.id)).toEqual(["/", "README.md", "ts/", "ts/a.ts"]);
  expect(readFileSync(join(outputDir, "index.html"), "utf8")).toContain("./graph.js");
});

test.each([
  { name: "an unknown flag", args: ["--watch"] },
  { name: "--port without a value", args: ["--port"] },
  { name: "--export without a value", args: ["--export"] },
  { name: "a port below 1024", args: ["--port", "1023"] },
  { name: "a port above 65535", args: ["--port", "65536"] },
  { name: "a port that is no integer", args: ["--port", "4321.5"] },
  { name: "two positional arguments", args: [".", "."] },
])("$name exits 2 with usage on stderr", ({ args }) => {
  const { repository, root } = createWorld();

  const result = runCommand([...args, "--no-open"], repository, root);

  expect(result.exitCode).toBe(EXIT_USAGE);
  expect(result.stderr).toStartWith("usage: repo-map visualize");
  expect(result.stdout).toBe("");
});

test("outside a git checkout it exits 1 with a repo-map: message", () => {
  const directory = createTemporaryDirectory();

  const result = runCommand(["--no-open", "--port", TEST_PORT], directory, createTemporaryDirectory());

  expect(result.exitCode).toBe(EXIT_FAILURE);
  expect(result.stderr).toStartWith("repo-map: ");
  expect(result.stdout).toBe("");
});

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

test("without --export it prints its URL, serves the page and the document, and exits 0 after SIGINT", async () => {
  const { repository, root } = createWorld();
  const command = Bun.spawn(["bun", CLI_PATH, "visualize", "--no-open", "--port", TEST_PORT], {
    cwd: repository,
    env: commandEnvironment(root),
    stdout: "pipe",
    stderr: "pipe",
  });

  try {
    const url = await readFirstLine(command.stdout);
    expect(url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/$/);
    const page = await fetch(url);
    expect(page.status).toBe(200);
    expect(await page.text()).toContain("./client.js");
    const graph = (await (await fetch(new URL("api/graph", url))).json()) as MapGraph;
    expect(graph.nodes.map((node) => node.id)).toContain("ts/a.ts");
  } finally {
    command.kill("SIGINT");
  }

  expect(await command.exited).toBe(EXIT_SUCCESS);
  expect(isProcessAlive(command.pid)).toBe(false);
});
