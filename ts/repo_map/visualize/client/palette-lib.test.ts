/** Tests of the palette's ranking: which entries match a query, in which order, and which ranges of a result are marked. */
import { expect, test } from "bun:test";
import type { SearchEntry } from "../types.ts";
import { type SearchResult, prepareSearch, rankEntries, resultRowHtml } from "./palette-lib.ts";

function entry(id: string, summary: string | null = null, text = ""): SearchEntry {
  return { id, summary, text };
}

interface RankingCase {
  name: string;
  entries: SearchEntry[];
  query: string;
  expectedIds: string[];
}

const RANKING_CASES: RankingCase[] = [
  {
    name: "name over path over summary over text",
    entries: [
      entry("docs/notes.md", null, "the graph is drawn here"),
      entry("src/other.ts", "Builds the graph document"),
      entry("graph/index.ts"),
      entry("src/graph.ts"),
    ],
    query: "graph",
    expectedIds: ["src/graph.ts", "graph/index.ts", "src/other.ts", "docs/notes.md"],
  },
  {
    name: "a directory's name is its last segment",
    entries: [entry("graph/a.ts"), entry("graph/")],
    query: "graph",
    expectedIds: ["graph/", "graph/a.ts"],
  },
  {
    name: "earlier matches first within a class",
    entries: [entry("x/zzserver.ts"), entry("x/server.ts"), entry("x/a", "the server"), entry("x/b", "server")],
    query: "server",
    expectedIds: ["x/server.ts", "x/zzserver.ts", "x/b", "x/a"],
  },
  {
    name: "tighter matches first within a class",
    entries: [entry("a/pal-ette.ts"), entry("a/palette.ts")],
    query: "palette",
    expectedIds: ["a/palette.ts", "a/pal-ette.ts"],
  },
  {
    name: "every word must match",
    entries: [entry("ts/server.ts"), entry("ts/visualize/server.ts"), entry("ts/visualize/page.ts")],
    query: "visualize server",
    expectedIds: ["ts/visualize/server.ts"],
  },
  {
    name: "a path typed without its separators matches",
    entries: [entry("ts/visualize/client/palette-lib.ts"), entry("ts/visualize/page.ts")],
    query: "visualizeclientpalettelib",
    expectedIds: ["ts/visualize/client/palette-lib.ts"],
  },
  {
    name: "case-insensitive in path, summary and text",
    entries: [entry("A/ReadMe.md"), entry("b", "Reads THE README"), entry("c", null, "see readme")],
    query: "README",
    expectedIds: ["A/ReadMe.md", "b", "c"],
  },
  {
    name: "ties in id order",
    entries: [entry("c/x.ts"), entry("a/x.ts"), entry("b/x.ts")],
    query: "x",
    expectedIds: ["a/x.ts", "b/x.ts", "c/x.ts"],
  },
  {
    name: "an empty query gives no results",
    entries: [entry("a.ts")],
    query: "   ",
    expectedIds: [],
  },
];

for (const rankingCase of RANKING_CASES) {
  test(`ranking: ${rankingCase.name}`, () => {
    const results = rankEntries(prepareSearch(rankingCase.entries), rankingCase.query);
    expect(results.map((result) => result.id)).toEqual(rankingCase.expectedIds);
  });
}

test("ranking: the limit keeps the best results", () => {
  const entries = [entry("c.ts"), entry("a.ts"), entry("b.ts")];
  expect(rankEntries(prepareSearch(entries), "ts", 2).map((result) => result.id)).toEqual(["a.ts", "b.ts"]);
});

interface MarkCase {
  name: string;
  entry: SearchEntry;
  query: string;
  expected: Omit<SearchResult, "id">;
}

const MARK_CASES: MarkCase[] = [
  {
    name: "a name match marks the name, the summary marks every word",
    entry: entry("ts/server.ts", "The server of the viewer"),
    query: "server view",
    expected: {
      nameStart: 3,
      pathMarks: [{ start: 3, end: 9 }],
      detail: { text: "The server of the viewer", marks: [{ start: 4, end: 10 }, { start: 18, end: 22 }] },
    },
  },
  {
    name: "a separator-free path match skips the separators",
    entry: entry("ts/visualize/page.ts"),
    query: "visualizepage",
    expected: { nameStart: 13, pathMarks: [{ start: 3, end: 12 }, { start: 13, end: 17 }], detail: null },
  },
  {
    name: "a text match shows its line",
    entry: entry("a.ts", "Summary", "first line\nthe Graph here\nlast"),
    query: "graph",
    expected: { nameStart: 0, pathMarks: [], detail: { text: "the Graph here", marks: [{ start: 4, end: 9 }] } },
  },
  {
    name: "a long text line is cut before its match",
    entry: entry("a.ts", null, `${"x".repeat(100)} graph`),
    query: "graph",
    expected: {
      nameStart: 0,
      pathMarks: [],
      detail: { text: `…${"x".repeat(39)} graph`, marks: [{ start: 41, end: 46 }] },
    },
  },
];

test("row html: escapes every string and wraps the marks", () => {
  const [result] = rankEntries(prepareSearch([entry("a/<b>.ts", "x & <b>")]), "b");
  const html = resultRowHtml(result as SearchResult, "stale", 0, "row-0");
  expect(html).not.toContain("<b>");
  expect(html).toContain('<span class="pl-dir">a/</span><span class="pl-name">&lt;<mark>b</mark>&gt;.ts</span>');
  expect(html).toContain("x &amp; &lt;<mark>b</mark>&gt;");
});

for (const markCase of MARK_CASES) {
  test(`marks: ${markCase.name}`, () => {
    const [result] = rankEntries(prepareSearch([markCase.entry]), markCase.query);
    expect(result).toEqual({ id: markCase.entry.id, ...markCase.expected });
  });
}
