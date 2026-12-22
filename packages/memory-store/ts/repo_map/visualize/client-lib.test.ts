/** Tests of the viewer page's shared pure logic: the state colours, the fragment codec, the title and the start page. */
import { expect, test } from "bun:test";
import type { KnownRepository } from "../index.ts";
import {
  STATE_COLORS,
  documentTitle,
  escapeHtml,
  fragmentOf,
  parseErrorNotice,
  parseFragment,
  repositoryEntryHtml,
  repositoryFragment,
  repositoryOfFragment,
  summarizeGraph,
} from "./client-lib.ts";
import { baseGraph, directoryNode, fileNode, withNodes } from "./client/test-fixtures.ts";

test("STATE_COLORS gives the four states four distinct colours", () => {
  expect(new Set(Object.values(STATE_COLORS)).size).toBe(4);
});

test("summarizeGraph counts file nodes per state and takes the overview line from the root directory node", () => {
  const graph = withNodes([
    { ...directoryNode("", null), state: "stale", summary: "The root overview." },
    { ...directoryNode("src", null), state: "current" },
    fileNode("a.ts", { state: "stale" }),
    fileNode("b.ts", { state: "stale" }),
    fileNode("src/c.ts", { state: "unexplored" }),
  ]);

  expect(summarizeGraph(graph)).toEqual({
    overviewLine: "The root overview.",
    fileCountByState: { stale: 2, unexplored: 1, check: 0, current: 0 },
  });
});

test("summarizeGraph gives no overview line when the root directory has no overview", () => {
  expect(summarizeGraph(baseGraph).overviewLine).toBeNull();
});

const AWKWARD_NAMES = ["plain", "with space", "a/b", "hash#name", "100%", "..", "ünïcode"];

test.each(AWKWARD_NAMES)("repositoryOfFragment reverses repositoryFragment for %p", (name) => {
  expect(repositoryOfFragment(repositoryFragment(name))).toBe(name);
});

test.each([
  ["no fragment, no repository to open", "", null, null],
  ["no fragment, the static copy's repository", "", "repo", "repo"],
  ["#/ is the start page", "#/", "repo", null],
  ["a fragment without the prefix is the start page", "#other", "repo", null],
  ["a fragment that does not decode stays as written", "#/%E0", null, "%E0"],
] as const)("repositoryOfFragment: %s", (_case, fragment, openRepository, shown) => {
  expect(repositoryOfFragment(fragment, openRepository)).toBe(shown);
});

const AWKWARD_NODE_IDS = [
  "a.ts",
  "ts/visualize/client.ts",
  "ts/visualize/",
  "/",
  "with space/file name.ts",
  "hash#dir/100%.md",
  "ünïcode/文件.ts",
  "a//b",
  "trailing%2F/",
];

test.each(AWKWARD_NAMES.flatMap((repository) => AWKWARD_NODE_IDS.map((selectedId) => ({ repository, selectedId }))))(
  "parseFragment reverses fragmentOf for $repository and $selectedId",
  (target) => {
    expect(parseFragment(fragmentOf(target))).toEqual(target);
  },
);

test.each([
  ["#/<name> is the repository without selection", "#/repo", { repository: "repo", selectedId: null }],
  ["a trailing slash is the repository without selection", "#/repo/", { repository: "repo", selectedId: null }],
  ["#/ is the start view", "#/", { repository: null, selectedId: null }],
  ["no fragment is the start view", "", { repository: null, selectedId: null }],
  ["a file", "#/repo/ts/a.ts", { repository: "repo", selectedId: "ts/a.ts" }],
  ["a directory", "#/repo/ts/", { repository: "repo", selectedId: "ts/" }],
  ["the root", "#/repo//", { repository: "repo", selectedId: "/" }],
] as const)("parseFragment: %s", (_case, fragment, target) => {
  expect(parseFragment(fragment)).toEqual(target);
});

test("fragmentOf writes the repository without selection as #/<name> and the start view as #/", () => {
  expect(fragmentOf({ repository: "my repo", selectedId: null })).toBe(`#/${encodeURIComponent("my repo")}`);
  expect(fragmentOf({ repository: null, selectedId: null })).toBe("#/");
});

test.each([
  ["selection", { repository: "repo", selectedId: "ts/visualize/" }, "ts/visualize/ · repo · repo-map"],
  ["repository without selection", { repository: "repo", selectedId: null }, "repo · repo-map"],
  ["start view", { repository: null, selectedId: null }, "repo-map"],
] as const)("documentTitle of a %s", (_case, target, title) => {
  expect(documentTitle(target)).toBe(title);
});

const ENTRY_MARKUP = {
  name: "<i>name</i> #1",
  checkoutDir: "/home/<i>path</i>",
  overviewLine: "<i>overview</i>",
  message: "<i>failed</i>",
};

function knownRepository(isAvailable: boolean): KnownRepository {
  return { name: ENTRY_MARKUP.name, checkoutDir: ENTRY_MARKUP.checkoutDir, isAvailable };
}

const loadedSummary = {
  overviewLine: ENTRY_MARKUP.overviewLine,
  fileCountByState: { stale: 3, check: 0, unexplored: 7, current: 11 },
};

test.each([
  ["loaded", { status: "loaded", summary: loadedSummary }, ENTRY_MARKUP.overviewLine],
  ["failed", { status: "failed", message: ENTRY_MARKUP.message }, ENTRY_MARKUP.message],
] as const)("repositoryEntryHtml of an available repository, %s: escapes and links to its fragment", (_case, load, shownText) => {
  const html = repositoryEntryHtml(knownRepository(true), load);

  expect(html).not.toContain("<i>");
  expect(html).toContain(escapeHtml(ENTRY_MARKUP.name));
  expect(html).toContain(escapeHtml(shownText));
  expect(html).toContain(`href="${escapeHtml(repositoryFragment(ENTRY_MARKUP.name))}"`);
});

test("repositoryEntryHtml of a loaded repository shows the count of each state", () => {
  const html = repositoryEntryHtml(knownRepository(true), { status: "loaded", summary: loadedSummary });

  for (const [state, count] of Object.entries(loadedSummary.fileCountByState)) {
    expect(html).toContain(`state-${state}"><span class="swatch"></span>${count} ${state}<`);
  }
});

test("repositoryEntryHtml of a repository that is not available shows its last path and no link", () => {
  const html = repositoryEntryHtml(knownRepository(false), { status: "loaded", summary: loadedSummary });

  expect(html).not.toContain("<i>");
  expect(html).toContain(escapeHtml(ENTRY_MARKUP.name));
  expect(html).toContain(escapeHtml(ENTRY_MARKUP.checkoutDir));
  expect(html).not.toContain("href=");
  expect(html).not.toContain(escapeHtml(ENTRY_MARKUP.overviewLine));
});

test.each([
  { parseErrorFileCount: 0, notice: null },
  { parseErrorFileCount: 1, notice: "1 file parsed with errors" },
  { parseErrorFileCount: 3, notice: "3 files parsed with errors" },
])("parseErrorNotice of $parseErrorFileCount is $notice", ({ parseErrorFileCount, notice }) => {
  expect(parseErrorNotice(parseErrorFileCount)).toBe(notice);
});
