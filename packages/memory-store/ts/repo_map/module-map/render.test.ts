import { expect, test } from "bun:test";
import { renderModuleMap, selectDirectoryPaths, type ModuleLineEntry } from "./render.ts";

test("renders indent, folder names and one line form per state", () => {
  const paths = ["README.md", "ts/", "ts/git.ts", "ts/module-map/", "ts/module-map/tree.ts", "ts/module-map/render.ts"];
  const entries = new Map<string, ModuleLineEntry>([
    ["README.md", { status: { state: "current" }, summary: "How to install and use repo-map" }],
    ["ts/git.ts", { status: { state: "stale" }, summary: "★ Git helpers, the only place that starts git" }],
    ["ts/module-map/tree.ts", { status: { state: "check", changedImports: ["ts/git.ts"] }, summary: "The tree" }],
    ["ts/module-map/render.ts", { status: { state: "unexplored" }, summary: null }],
  ]);
  expect(renderModuleMap(paths, entries)).toBe(
    [
      "- README.md — How to install and use repo-map",
      "- ts/",
      "  - git.ts — ! ★ Git helpers, the only place that starts git",
      "  - module-map/",
      "    - tree.ts — ~ The tree",
      "    - render.ts — ?",
    ].join("\n") + "\n",
  );
});

test("no paths render the empty string", () => {
  expect(renderModuleMap([], new Map([["a", { status: { state: "current" }, summary: "x" }]]))).toBe("");
});

test("a directory listed with its ancestor appears once, in tree order", () => {
  const paths = ["a.ts", "ts/", "ts/git.ts", "ts/module-map/", "ts/module-map/tree.ts"];
  expect(selectDirectoryPaths(paths, ["ts/module-map", "ts"])).toEqual([
    "ts/",
    "ts/git.ts",
    "ts/module-map/",
    "ts/module-map/tree.ts",
  ]);
});
