// The `show_plot` tool (src/tools/plot.ts) over a real folder and a faked backend.
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Json } from "harness-bridge";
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
  image = () => ({ data: "aW1hZ2U=", notes: [] });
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

test("a draft answers its image and number, and is shown by that number alone, with the script", async () => {
  const draft = await server.callTool("show_plot", { title: "Sine", script: "print(1)" });
  expect(draft.images).toEqual(["aW1hZ2U="]);
  expect(JSON.stringify(draft)).toContain("This is draft 1.");
  expect(shown).toEqual([]);

  const result = await server.callTool("show_plot", { draft: 1 });
  expect(result.isError).toBe(false);
  expect(shown.map((part) => part.content)).toEqual([{ title: "Sine", script: "print(1)", figure: FIGURE }]);
});

test("a draft names what is hard to read in its drawing", async () => {
  image = () => ({ data: "aW1hZ2U=", notes: ['"Sine" overlaps "x".', '"cos" is cut off at the edge.'] });
  const draft = await server.callTool("show_plot", { title: "Sine", script: "a" });

  expect(JSON.stringify(draft)).toContain('is cut off at the edge.');
  expect(draft.images).toEqual(["aW1hZ2U="]);
});

test("an earlier draft can be shown, under another title and with its number as text", async () => {
  await server.callTool("show_plot", { title: "Sine", script: "a" });
  await server.callTool("show_plot", { title: "Sine", script: "b" });
  await server.callTool("show_plot", { title: "Final", draft: "1" });

  expect(shown.map((part) => part.content)).toEqual([{ title: "Final", script: "a", figure: FIGURE }]);
});

test("a draft that is not there is refused with those that are", async () => {
  await server.callTool("show_plot", { title: "Sine", script: "a" });
  const result = await server.callTool("show_plot", { draft: 7 });

  expect(result.isError).toBe(true);
  expect(JSON.stringify(result)).toContain("These are: 1.");
  expect((await server.callTool("show_plot", { title: "Sine" })).isError).toBe(true);
  expect(shown).toEqual([]);
});

test("the oldest drafts go once all together are too large", async () => {
  draw = () => ({ data: [{ text: "x".repeat(7 * 1024 * 1024) }], layout: {} });
  for (let number = 1; number <= 10; number++) await server.callTool("show_plot", { title: "Big", script: `${number}` });

  expect((await server.callTool("show_plot", { draft: 1 })).isError).toBe(true);
  expect((await server.callTool("show_plot", { draft: 10 })).isError).toBe(false);
});

test.each([
  [{ title: { text: "<b>Sine wave</b><br><sup>and its slope</sup>" } }, "Sine wave"],
  [{ title: "Sine" }, "Sine"],
  [{}, "Plot"],
])("a script without a title is drawn and named after its figure %j", async (layout, title) => {
  draw = () => ({ data: [], layout });
  await server.callTool("show_plot", { script: "a" });
  await server.callTool("show_plot", { draft: 1 });
  expect(shown[0]!.content).toMatchObject({ title });
});

test("a failed script answers its error and shows nothing", async () => {
  draw = () => { throw new BackendError(422, "NameError: name 'np' is not defined"); };

  const result = await server.callTool("show_plot", { title: "Sine", script: "np" });

  expect(result.isError).toBe(true);
  expect(JSON.stringify(result)).toContain("NameError");
  expect(shown).toEqual([]);
});

test("the figure shown is the drafted one, also of a script that draws another each time", async () => {
  let run = 0;
  draw = () => ({ data: [{ y: [run++] }], layout: {} });

  await server.callTool("show_plot", { title: "Noise", script: "random" });
  await server.callTool("show_plot", { draft: 1 });

  expect(run).toBe(1);
  expect(shown.map((part) => part.content)).toEqual([{ title: "Noise", script: "random", figure: { data: [{ y: [0] }], layout: {} } }]);
});

test("a figure file of the working directory is shown", async () => {
  await server.callTool("show_plot", { title: "Run", file: "run.plot.json" });
  await server.callTool("show_plot", { draft: 1 });

  expect(shown.map((part) => part.content)).toEqual([{ title: "Run", script: null, figure: FIGURE }]);
});

test.each<{ [key: string]: string }>([
  { title: "No source" },
  { title: "Both", script: "x", file: "run.plot.json" },
  { title: "Outside", file: "../outside.plot.json" },
  { title: "No figure", file: "notes.json" },
])("%j is refused as a draft already", async (input) => {
  expect((await server.callTool("show_plot", input)).isError).toBe(true);
  expect(shown).toEqual([]);
});

test("a draft whose image cannot be drawn says so instead of failing", async () => {
  image = () => { throw new BackendError(503, "No Chrome is installed"); };

  const result = await server.callTool("show_plot", { title: "Sine", script: "print(1)" });

  expect(result.isError).toBe(false);
  expect(JSON.stringify(result)).toContain("No Chrome is installed");
  expect((await server.callTool("show_plot", { draft: 1 })).isError).toBe(false);
});

test("a chat gets the shown figure as the result, publishes no part and passes no file", async () => {
  const [tool] = plotTools(fakeToolDeps({
    publishUiPart: async (part: PublishedUiPart) => void shown.push(part),
    requestBackend: (async (_method, path) => (path === "/plots/image" ? image() : FIGURE)) as ToolDeps["requestBackend"],
  }));
  const context = { session: "chat-7", role: "chat", signal: new AbortController().signal } as unknown as ToolContext;
  const plot = { title: "Sine", script: "print(1)" };
  image = () => ({ data: "aW1hZ2U=", notes: ['"cos" is cut off at the edge.'] });

  const file = await tool!.call({ title: "Run", file: "run.plot.json" }, context);
  const draft = await tool!.call(plot, context);
  const result = await tool!.call({ draft: 1 }, context);

  expect(file.isError).toBe(true);
  expect(draft.structured).toEqual({ ...plot, draft: 1, note: expect.stringContaining('"cos" is cut off') });
  expect(result.structured).toEqual({ ...plot, figure: FIGURE });
  expect(shown).toEqual([]);
});

test("a chat is offered show_plot without files of a working directory, which it does not have", async () => {
  const [plot] = plotTools(fakeToolDeps({}));

  const chat = await plot!.listingFor!("chat", undefined);
  const thread = await plot!.listingFor!("coding", undefined);

  expect(JSON.stringify(chat.inputSchema)).not.toContain('"file"');
  expect(chat.description).not.toContain("working directory");
  expect(JSON.stringify(thread.inputSchema)).toContain('"file"');
  expect(thread.description).toContain("working directory");
});

const edit = (old: string, replacement: string) => [{ old, new: replacement }];

test("edits draw a new draft from the script of an earlier one, which stays as it was", async () => {
  const scripts: unknown[] = [];
  draw = (body) => { scripts.push((body as { script: string }).script); return FIGURE; };
  await server.callTool("show_plot", { title: "Sine", script: "color = 'red'" });
  await server.callTool("show_plot", { draft: 1, edits: edit("red", "blue") });
  await server.callTool("show_plot", { draft: 1, edits: edit("red", "green") });
  await server.callTool("show_plot", { edits: edit("green", "black") });
  await server.callTool("show_plot", { draft: 2 });

  expect(scripts).toEqual(["color = 'red'", "color = 'blue'", "color = 'green'", "color = 'black'"]);
  expect(shown.map((part) => part.content)).toEqual([{ title: "Sine", script: "color = 'blue'", figure: FIGURE }]);
});

test("a failed script is repaired by edits and cannot be shown", async () => {
  draw = () => { throw new BackendError(422, "backend POST /plots: NameError", "NameError"); };
  const failed = await server.callTool("show_plot", { title: "Sine", script: "np" });
  expect(JSON.stringify(failed)).toContain("Draft 1 was not drawn.");
  expect(JSON.stringify(failed)).not.toContain("backend POST");
  expect((await server.callTool("show_plot", { draft: 1 })).isError).toBe(true);

  draw = () => FIGURE;
  expect((await server.callTool("show_plot", { draft: 1, edits: edit("np", "numpy") })).isError).toBe(false);
  await server.callTool("show_plot", { draft: 2 });
  expect(shown.map((part) => part.content)).toEqual([{ title: "Sine", script: "numpy", figure: FIGURE }]);
});

test.each<[string, { [key: string]: Json }, string]>([
  ["text that is not there", { draft: 1, edits: edit("z", "y") }, "was not found"],
  ["text that occurs twice", { draft: 1, edits: edit("a", "y") }, "occurs 2 times"],
  ["a draft that is not kept", { draft: 9, edits: edit("b", "y") }, "These are: 1, 2."],
  ["a draft from a file", { draft: 2, edits: edit("b", "y") }, "from a file"],
  ["a whole script as well", { script: "c", edits: edit("b", "y") }, "Pass either"],
])("edits of %s are refused", async (_case, input, reason) => {
  await server.callTool("show_plot", { title: "Sine", script: "a a b" });
  await server.callTool("show_plot", { title: "Run", file: "run.plot.json" });
  const result = await server.callTool("show_plot", input);

  expect(result.isError).toBe(true);
  expect(JSON.stringify(result)).toContain(reason);
});

test("a second script in a row that is not drawn is to be thrown away, until one is drawn", async () => {
  const advice: boolean[] = [];
  for (const works of [false, false, true, false]) {
    draw = () => { if (!works) throw new BackendError(422, "NameError", "NameError"); return FIGURE; };
    advice.push(JSON.stringify(await server.callTool("show_plot", { title: "Sine", script: "a" })).includes("stop repairing"));
  }
  expect(advice).toEqual([false, true, false, false]);
});

test.each<[string, { [key: string]: Json }, boolean]>([
  ["an angle per point", { angle: [0, 90] }, true],
  ["packed angles", { angle: { dtype: "f4", bdata: "AAAAAA==" } }, true],
  ["one angle for all", { angle: 45 }, false],
  ["an angle per point on top of the line's", { angle: [0, 90], angleref: "previous" }, true],
  ["arrows along a line", { angleref: "previous" }, false],
  ["no angle", {}, false],
])("a draft with %s gets the note on marker angles only where it is a direction", async (_case, marker, isNoted) => {
  draw = () => ({ data: [{ marker }], layout: {} });
  const draft = JSON.stringify(await server.callTool("show_plot", { title: "Field", script: "a" }));
  expect(draft.includes("turns clockwise")).toBe(isNoted);
});

test("a figure Plotly fails on is a failed draft: it can be repaired, not shown", async () => {
  image = () => { throw new BackendError(422, "x mixes numbers and lists", "x mixes numbers and lists"); };
  const draft = await server.callTool("show_plot", { title: "Sine", script: "a" });
  expect(draft.isError).toBe(true);
  expect(JSON.stringify(draft)).toContain("Draft 1 was not drawn.");
  expect(JSON.stringify(draft)).toContain("x mixes numbers and lists");
  expect((await server.callTool("show_plot", { draft: 1 })).isError).toBe(true);
  expect(shown).toEqual([]);
});

test("empty edits next to a script or a draft count as none", async () => {
  await server.callTool("show_plot", { title: "Sine", script: "a", edits: [] });
  await server.callTool("show_plot", { draft: 1, edits: [] });
  await server.callTool("show_plot", { title: "Sine", script: "b", edits: "[]" });
  expect((await server.callTool("show_plot", { draft: 1, edits: "[]" })).isError).toBeFalsy();
  expect((await server.callTool("show_plot", { draft: 1, edits: "[{" })).isError).toBe(true);
  expect(shown).toHaveLength(2);
});

test("a draft of null counts as none: edits change the latest draft", async () => {
  await server.callTool("show_plot", { title: "Sine", script: "red" });
  expect((await server.callTool("show_plot", { draft: null, edits: edit("red", "blue") })).isError).toBe(false);
  await server.callTool("show_plot", { draft: 2 });
  expect(shown.map((part) => part.content)).toEqual([{ title: "Sine", script: "blue", figure: FIGURE }]);

  expect(JSON.stringify(await server.callTool("show_plot", { draft: null }))).toContain("Pass `script` to draw a draft");
});

test("a script whose figure is too large becomes a draft that can be edited but not shown", async () => {
  draw = () => ({ data: [{ text: "x".repeat(17 * 1024 * 1024) }], layout: {} });
  const large = await server.callTool("show_plot", { title: "Big", script: "points = 9" });
  expect(large.isError).toBe(true);
  expect(JSON.stringify(large)).toContain("has 17 MB, at most 16 MB can be shown.");
  expect((await server.callTool("show_plot", { draft: 1 })).isError).toBe(true);

  draw = () => FIGURE;
  expect((await server.callTool("show_plot", { draft: 1, edits: edit("9", "1") })).isError).toBe(false);
});
