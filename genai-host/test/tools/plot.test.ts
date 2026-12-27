// The `show_plot` tool (src/tools/plot.ts) over a real folder and a faked backend.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ToolContext } from "harness-bridge/tools";
import { BackendError } from "../../src/tools/backend";
import type { PublishedUiPart, ToolDeps } from "../../src/tools/deps";
import { plotTools } from "../../src/tools/plot";
import { fakeToolDeps, startToolServer, type TestToolServer } from "../support/toolServer";

const FIGURE = { data: [{ y: [1, 2] }], layout: {} };

let root: string;
let shown: PublishedUiPart[];
let server: TestToolServer;
let draw: (body: unknown) => unknown;
let image: () => unknown;

beforeEach(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "show-plot-")));
  await mkdir(join(root, "work"));
  await writeFile(join(root, "work/run.plot.json"), JSON.stringify(FIGURE));
  await writeFile(join(root, "work/notes.json"), "{}");
  await writeFile(join(root, "outside.plot.json"), JSON.stringify(FIGURE));
  shown = [];
  draw = () => FIGURE;
  image = () => ({ data: "aW1hZ2U=" });
  const deps = fakeToolDeps({
    sessionWorkspace: async () => join(root, "work"),
    publishUiPart: async (part: PublishedUiPart) => void shown.push(part),
    requestBackend: (async (_method, path, options) => (path === "/plots/image" ? image() : draw(options?.body))) as ToolDeps["requestBackend"],
  });
  server = await startToolServer({ tools: plotTools(deps) });
});
afterEach(async () => {
  await server.close();
  await rm(root, { recursive: true });
});

test("a script's figure is shown under its title, with the script", async () => {
  await server.callTool("show_plot", { title: "Draft", show: false, script: "print(1)" });
  const result = await server.callTool("show_plot", { title: "Sine", show: true, script: "print(1)" });

  expect(result.isError).toBe(false);
  expect(shown.map((part) => part.content)).toEqual([{ title: "Sine", script: "print(1)", figure: FIGURE }]);
});

test("a failed script answers its error and shows nothing", async () => {
  draw = () => { throw new BackendError(422, "NameError: name 'np' is not defined"); };

  const result = await server.callTool("show_plot", { title: "Sine", show: false, script: "np" });

  expect(result.isError).toBe(true);
  expect(JSON.stringify(result)).toContain("NameError");
  expect(shown).toEqual([]);
});

test("the figure shown is the drafted one, also of a script that draws another each time", async () => {
  let run = 0;
  draw = () => ({ data: [{ y: [run++] }], layout: {} });

  await server.callTool("show_plot", { title: "Noise", show: false, script: "random" });
  await server.callTool("show_plot", { title: "Noise", show: true, script: "random" });

  expect(run).toBe(1);
  expect(shown.map((part) => part.content)).toEqual([{ title: "Noise", script: "random", figure: { data: [{ y: [0] }], layout: {} } }]);
});

test("a figure file of the working directory is shown", async () => {
  await server.callTool("show_plot", { title: "Run", show: false, file: "run.plot.json" });
  await server.callTool("show_plot", { title: "Run", show: true, file: "run.plot.json" });

  expect(shown.map((part) => part.content)).toEqual([{ title: "Run", script: null, figure: FIGURE }]);
});

test.each<{ [key: string]: string }>([
  { title: "No source" },
  { title: "Both", script: "x", file: "run.plot.json" },
  { title: " ", script: "x" },
  { title: "Outside", file: "../outside.plot.json" },
  { title: "No figure", file: "notes.json" },
])("%j is refused as a draft already", async (input) => {
  expect((await server.callTool("show_plot", { ...input, show: false })).isError).toBe(true);
  expect(shown).toEqual([]);
});

test("a script changed since its draft becomes a draft first and is shown by the next call", async () => {
  await server.callTool("show_plot", { title: "Sine", show: false, script: "print(1)" });

  const result = await server.callTool("show_plot", { title: "Sine", show: true, script: "print(2)" });

  expect(result.isError).toBe(false);
  expect(result.images).toEqual(["aW1hZ2U="]);
  expect(JSON.stringify(result)).toContain("Not shown to the user yet");
  expect(shown).toEqual([]);

  await server.callTool("show_plot", { title: "Sine", show: true, script: "print(2)" });
  expect(shown).toHaveLength(1);
});

test("a draft answers its image to the agent and shows the user nothing", async () => {
  const result = await server.callTool("show_plot", { title: "Sine", script: "print(1)", show: false });

  expect(result.isError).toBe(false);
  expect(result.images).toEqual(["aW1hZ2U="]);
  expect(shown).toEqual([]);
});

test("a draft whose image cannot be drawn says so instead of failing", async () => {
  image = () => { throw new BackendError(422, "No Chrome is installed"); };

  const result = await server.callTool("show_plot", { title: "Sine", script: "print(1)", show: false });

  expect(result.isError).toBe(false);
  expect(JSON.stringify(result)).toContain("No Chrome is installed");
  expect((await server.callTool("show_plot", { title: "Sine", script: "print(1)", show: true })).isError).toBe(false);
});

test("a call that does not say whether it shows the plot is a draft", async () => {
  expect((await server.callTool("show_plot", { title: "Sine", script: "print(1)" })).images).toEqual(["aW1hZ2U="]);
  expect(shown).toEqual([]);
});

test("a chat gets the shown figure as the result, publishes no part and passes no file", async () => {
  const [tool] = plotTools(fakeToolDeps({
    publishUiPart: async (part: PublishedUiPart) => void shown.push(part),
    requestBackend: (async (_method, path) => (path === "/plots/image" ? image() : FIGURE)) as ToolDeps["requestBackend"],
  }));
  const context = { session: "chat-7", role: "chat", signal: new AbortController().signal } as unknown as ToolContext;
  const plot = { title: "Sine", script: "print(1)" };

  const file = await tool!.call({ title: "Run", show: false, file: "run.plot.json" }, context);
  await tool!.call({ ...plot, show: false }, context);
  const result = await tool!.call({ ...plot, show: true }, context);

  expect(file.isError).toBe(true);
  expect(result.structured).toEqual({ ...plot, figure: FIGURE });
  expect(shown).toEqual([]);
});

test("a chat is offered show_plot without files of a working directory, which it does not have", async () => {
  const [plot] = plotTools(fakeToolDeps({}));

  const chat = await plot!.listingFor!("chat", undefined);
  const thread = await plot!.listingFor!("coding", undefined);

  expect(chat.inputSchema).toMatchObject({ required: ["title", "script", "show"] });
  expect(JSON.stringify(chat.inputSchema)).not.toContain('"file"');
  expect(chat.description).not.toContain("working directory");
  expect(JSON.stringify(thread.inputSchema)).toContain('"file"');
  expect(thread.description).toContain("working directory");
});
