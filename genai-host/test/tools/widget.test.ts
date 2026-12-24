// The `show_widget` tool (src/tools/widget.ts) over a fake widget store that keeps every saved version.
import { afterEach, beforeEach, expect, test } from "bun:test";
import type { Widget } from "../../src/tools/deps";
import { widgetTools } from "../../src/tools/widget";
import { fakeToolDeps, startToolServer, type TestToolServer } from "../support/toolServer";

let saved: Widget[];
let server: TestToolServer;

beforeEach(async () => {
  saved = [];
  const widgets = {
    save: async (_session: unknown, widget: Widget) => void saved.push(widget),
    read: async (_session: unknown, id: string) => saved.findLast((widget) => widget.widget === id),
  };
  server = await startToolServer({ tools: widgetTools(fakeToolDeps({ widgets })) });
});
afterEach(() => server.close());

const show = (args: Parameters<TestToolServer["callTool"]>[1]) => server.callTool("show_widget", args);

test("a new widget is saved and the model gets its id, not the page", async () => {
  const result = await show({ title: "Costs", html: "<p>12 EUR</p>" });

  expect(saved).toEqual([{ widget: saved[0].widget, title: "Costs", html: "<p>12 EUR</p>" }]);
  expect(result.isError).toBe(false);
  expect(result.text).toContain(saved[0].widget);
  expect(result.text).not.toContain("12 EUR");
});

test("edits replace exact text of the newest version and keep the title", async () => {
  await show({ title: "Costs", html: "<p>12 EUR</p>" });
  const { widget } = saved[0];
  await show({ widget, edits: [{ old: "12", new: "13" }] });
  await show({ widget, edits: [{ old: "13 EUR", new: "$& USD" }] });

  expect(saved.at(-1)).toEqual({ widget, title: "Costs", html: "<p>$& USD</p>" });
});

test("an edit that is missing or ambiguous changes nothing", async () => {
  await show({ title: "Costs", html: "<p>a a</p>" });
  const { widget } = saved[0];
  const ambiguous = await show({ widget, edits: [{ old: "a", new: "b" }] });
  const missing = await show({ widget, edits: [{ old: "z", new: "b" }] });

  expect(ambiguous).toMatchObject({ isError: true, text: expect.stringContaining("occurs 2 times") });
  expect(missing).toMatchObject({ isError: true, text: expect.stringContaining("was not found") });
  expect(saved).toHaveLength(1);
});

test("refuses an unknown widget, a new one without a title and a page beyond the limit", async () => {
  expect((await show({ widget: "nope", html: "<p>x</p>" })).isError).toBe(true);
  expect((await show({ html: "<p>x</p>" })).isError).toBe(true);
  expect((await show({ title: "Big", html: "x".repeat(512 * 1024 + 1) })).isError).toBe(true);
  expect(saved).toHaveLength(0);
});
