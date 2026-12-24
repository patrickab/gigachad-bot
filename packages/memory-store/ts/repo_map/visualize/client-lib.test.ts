/** Tests of the viewer page's shared pure logic: the fragment codec, the title and the start page. */
import { expect, test } from "bun:test";
import type { KnownRepository } from "../index.ts";
import {
  documentTitle,
  escapeHtml,
  fragmentOf,
  parseErrorNotice,
  parseFragment,
  repositoryEntryHtml,
  repositoryFragment,
  summarizeGraph,
} from "./client-lib.ts";
import { baseGraph, directoryNode, fileNode, withNodes } from "./client/test-fixtures.ts";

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

const AWKWARD_NODE_IDS = [
  null,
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
  ["#/<name> is the repository without selection", "#/repo", null, { repository: "repo", selectedId: null }],
  ["a trailing slash is the repository without selection", "#/repo/", null, { repository: "repo", selectedId: null }],
  ["#/ is the start view, also in the static copy", "#/", "repo", { repository: null, selectedId: null }],
  ["no fragment is the start view", "", null, { repository: null, selectedId: null }],
  ["no fragment is the static copy's repository", "", "repo", { repository: "repo", selectedId: null }],
  ["a fragment without the prefix is the start view", "#other", "repo", { repository: null, selectedId: null }],
  ["a fragment that does not decode stays as written", "#/%E0", null, { repository: "%E0", selectedId: null }],
  ["a file", "#/repo/ts/a.ts", null, { repository: "repo", selectedId: "ts/a.ts" }],
  ["a directory", "#/repo/ts/", null, { repository: "repo", selectedId: "ts/" }],
  ["the root", "#/repo//", null, { repository: "repo", selectedId: "/" }],
] as const)("parseFragment: %s", (_case, fragment, openRepository, target) => {
  expect(parseFragment(fragment, openRepository)).toEqual(target);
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
