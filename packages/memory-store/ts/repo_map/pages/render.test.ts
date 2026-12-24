import { expect, test } from "bun:test";
import type { Overview } from "../types.ts";
import { renderPage } from "./render.ts";

const OVERVIEW_TEXT = "The git helpers.\n\n- Only place that starts git";

function overview(stale: Overview["stale"] = []): Overview {
  return {
    text: OVERVIEW_TEXT,
    parts: { summary: null, description: OVERVIEW_TEXT, boundaries: [], whereToChange: [] },
    version: "v-7f3a",
    author: { role: "coder", id: "task-42" },
    time: "2025-01-02T03:04:05.000Z",
    stale,
  };
}

test("the overview shows version, author, time and its text unchanged, without stale mark when current", () => {
  const text = renderPage({ directory: "ts", overview: overview() });
  for (const part of ["v-7f3a", "coder", "task-42", "2025-01-02T03:04:05.000Z", OVERVIEW_TEXT]) {
    expect(text).toContain(part);
  }
  expect(text).not.toContain("Stale");
  expect(text.endsWith("\n")).toBe(true);
  expect(text.endsWith("\n\n")).toBe(false);
});

test("a stale overview names the path of every reason", () => {
  const stale: Overview["stale"] = [
    { kind: "file_added", path: "ts/new.ts" },
    { kind: "child_overview_replaced", path: "ts/module-map" },
  ];
  const text = renderPage({ directory: "ts", overview: overview(stale) });
  expect(text).toContain("Stale");
  expect(text).toContain("ts/new.ts");
  expect(text).toContain("ts/module-map");
});

test("a page without overview says none is written", () => {
  expect(renderPage({ directory: "ts", overview: null })).toContain("None written yet");
});

test("the root has a title", () => {
  const title = renderPage({ directory: "", overview: overview() }).split("\n")[0];
  expect(title.replace(/^#+/, "").trim()).not.toBe("");
});
