/** The report's grouping and counts, and that no model-written text reaches past its own finding. */
import { expect, test } from "bun:test";
import type { Exploration, Finding } from "./records.ts";
import { overviewMarkdown, reportMarkdown } from "./report.ts";

const written = { seq: 1, at: "2026-01-01T00:00:00.000Z", by: "finder" };
const exploration: Exploration = { ...written, id: "exploration-1", goal: "Find bugs", yardstick: "A user notices it", repository: "shop" };

function finding(id: string, fields: Partial<Finding> = {}): Finding {
  return {
    ...written,
    id,
    title: `title of ${id}`,
    kind: "bug",
    area: "cart",
    file: "src/cart.ts",
    line: 7,
    evidence: "the total is wrong",
    proposed_change: "sum the items",
    expected_gain: "a right total",
    added_complexity: "none",
    rank: "high",
    boundary: [],
    status: "confirmed",
    status_reason: "reproduced",
    gain: null,
    complexity: null,
    duplicate_of: "",
    session: "",
    resolution: null,
    resolved_commit: "",
    resolved_on: "",
    resolution_reason: "",
    ...fields,
  };
}

/** The report's own headings as a Markdown parser sees them; those inside a quoted text are not among them. */
function headings(markdown: string): string[] {
  const html = Bun.markdown.html(markdown).replace(/<blockquote>.*?<\/blockquote>/gs, "");
  return [...html.matchAll(/<h([1-6])>(.*?)<\/h\1>/gs)].map(([, level, title]) => `${"#".repeat(Number(level))} ${title}`);
}

test("confirmed findings are grouped by rank in the fixed order, then by area", () => {
  const report = reportMarkdown(exploration, [
    finding("finding-1", { rank: "medium" }),
    finding("finding-2", { rank: "critical", area: "search" }),
    finding("finding-3", { rank: "critical", area: "cart" }),
    finding("finding-4", { rank: "critical", area: "search" }),
  ]);
  expect(headings(report)).toEqual([
    "# Exploration report",
    "## Critical",
    "### cart",
    "#### finding-3: title of finding-3",
    "### search",
    "#### finding-2: title of finding-2",
    "#### finding-4: title of finding-4",
    "## Medium",
    "### cart",
    "#### finding-1: title of finding-1",
  ]);
});

test("confirmed findings about the same folders stand under one boundary with their rank, the highest first", () => {
  const decoupling = (id: string, rank: Finding["rank"], ...boundary: string[]) => finding(id, { kind: "structure", rank, boundary });
  const report = reportMarkdown(exploration, [
    decoupling("finding-1", "medium", "src/store", "src/routes"),
    decoupling("finding-2", "critical", "src/routes", "src/store"),
    decoupling("finding-3", "high", "src/routes-old", "src/store"),
    decoupling("finding-4", "high", "src/store", "src/routes/api"),
    finding("finding-5", { kind: "map error" }),
    finding("finding-6"),
  ]);
  expect(headings(report)).toEqual([
    "# Exploration report",
    "## High",
    "### cart",
    "#### finding-6: title of finding-6",
    "## Decoupling",
    "### src/routes | src/store",
    "#### finding-2: title of finding-2",
    "#### finding-1: title of finding-1",
    "### src/routes/api | src/store",
    "#### finding-4: title of finding-4",
    "### src/routes-old | src/store",
    "#### finding-3: title of finding-3",
    "## Map errors",
    "### cart",
    "#### finding-5: title of finding-5",
  ]);
  expect(report.match(/(?<=^- Rank: ).*$/gm)).toEqual(["critical", "medium", "high", "high"]);
});

test("a report without a confirmed boundary has no section for decoupling", () => {
  const proposed = finding("finding-2", { kind: "structure", boundary: ["src/store", "src/routes"], status: "proposed" });
  expect(headings(reportMarkdown(exploration, [finding("finding-1"), proposed]))).not.toContain("## Decoupling");
});

test("confirmed map errors stand in a section of their own after the ranks", () => {
  const codeFinding = finding("finding-2", { rank: "medium" });
  const rejected = finding("finding-3", { kind: "map error", status: "rejected" });
  const report = reportMarkdown(exploration, [finding("finding-1", { kind: "map error", rank: "critical" }), codeFinding, rejected]);
  expect(headings(report)).toEqual([
    "# Exploration report",
    "## Medium",
    "### cart",
    "#### finding-2: title of finding-2",
    "## Map errors",
    "### cart",
    "#### finding-1: title of finding-1",
    "## Rejected",
  ]);
  expect(headings(reportMarkdown(exploration, [codeFinding, rejected]))).not.toContain("## Map errors");
});

test("every status is counted, zeros included", () => {
  expect(reportMarkdown(exploration, [])).toContain("0 proposed, 0 confirmed, 0 rejected, 0 duplicate");
  const findings = [finding("finding-1"), finding("finding-2", { status: "proposed" }), finding("finding-3", { status: "proposed" })];
  expect(reportMarkdown(exploration, findings)).toContain("2 proposed, 1 confirmed, 0 rejected, 0 duplicate");
});

test("proposed and duplicate findings appear in the counts only", () => {
  const report = reportMarkdown(exploration, [
    finding("finding-1", { status: "proposed" }),
    finding("finding-2", { status: "duplicate", duplicate_of: "finding-1" }),
  ]);
  expect(report).toContain("1 proposed, 0 confirmed, 0 rejected, 1 duplicate");
  expect(report).not.toContain("finding-");
  expect(headings(report)).toEqual(["# Exploration report"]);
});

const fixed = { resolution: "fixed", resolved_commit: "abc1234", resolved_on: "2026-02-03", resolution_reason: "guarded now" } as const;
const resolvedAndOpen = [
  finding("finding-1", fixed),
  finding("finding-2", { status: "duplicate", duplicate_of: "finding-1" }),
  finding("finding-3", { status: "rejected", ...fixed }),
  finding("finding-4", { kind: "map error", ...fixed }),
  finding("finding-5", { kind: "structure", boundary: ["src/a", "src/b"], ...fixed }),
  finding("finding-6"),
  finding("finding-7", { status: "proposed" }),
];

test("by default resolved findings and their duplicates are in no section but counted per kind", () => {
  const report = reportMarkdown(exploration, resolvedAndOpen);
  expect(headings(report)).toEqual(["# Exploration report", "## High", "### cart", "#### finding-6: title of finding-6"]);
  expect(report).toContain("- bug: 2 unresolved (1 confirmed), 3 resolved");
  expect(report).toContain("- map error: 0 unresolved (0 confirmed), 1 resolved");
  expect(report).toContain("- structure: 0 unresolved (0 confirmed), 1 resolved");
});

test("with all a rejected finding that was fixed shows its verdict and its resolution", () => {
  const report = reportMarkdown(exploration, resolvedAndOpen, { all: true });
  const rejected = report.slice(report.indexOf("## Rejected"));
  expect(rejected).toContain("reproduced [fixed at abc1234 on 2026-02-03: guarded now]");
  expect(report).toContain("- Resolution: fixed at abc1234 on 2026-02-03: guarded now");
});

test("a rejected finding is one line with its reason", () => {
  const report = reportMarkdown(exploration, [finding("finding-1", { status: "rejected", status_reason: "not reachable:\n# the caller\r\n\nchecks it" })]);
  const rejected = report.slice(report.indexOf("## Rejected")).trim().split("\n");
  expect(rejected).toEqual(["## Rejected", "", "- finding-1: title of finding-1 (`src/cart.ts:7`): not reachable: # the caller checks it"]);
});

test.each([
  ["headings", "# Big\n## Rejected\nSetext\n---"],
  ["an open fence", "```ts\nconst total = 0;"],
  ["an open fence in a list", "- a\n  ```\nb <!-- c"],
  ["an indented fence closed at the line's start", "a\n  ```\nb\n```\nc <!-- d"],
  ["an open HTML comment", "a <!-- b"],
  ["open HTML tags", "<details><summary>a\n\n<script>"],
  ["a code span over two lines", "a ` b\n` <!-- ` c"],
  ["escaped backticks", "\\` <!-- `"],
  ["a backtick in a link's destination", "[a](x`y) <script> `"],
  ["a backtick in a link's destination on the next line", "[a](\nx`y) <script> `"],
  ["a backtick in a link's title", "[a](x\n\"t`t\") <script> `"],
  ["a backtick in a link's reference", "[a][b`c] <script> `\n\n[b`c]: x`"],
  ["a backslash before the end of a code span with a pipe", "`a|\\`\n`<script>`"],
  ["a table cell that ends a code span", "| a | b |\n|---|---|\n| `c | d <!-- ` |"],
])("%s in a text leaves the later headings intact", (_name, evidence) => {
  const hostile = finding("finding-1", { evidence, status_reason: evidence });
  const later = [finding("finding-2", { area: "search" }), finding("finding-3", { status: "rejected", status_reason: evidence })];
  const report = reportMarkdown({ ...exploration, goal: evidence }, [hostile, ...later]);
  expect(headings(report)).toEqual([
    "# Exploration report",
    "## High",
    "### cart",
    "#### finding-1: title of finding-1",
    "### search",
    "#### finding-2: title of finding-2",
    "## Rejected",
  ]);
  expect(Bun.markdown.html(report)).not.toMatch(/<!--|<details|<script/);
});

test("a plain link keeps its target and the code beside it", () => {
  const evidence = "[a](https://a.b/c) and [d][e] call `Map<string>`";
  expect(reportMarkdown(exploration, [finding("finding-1", { evidence })])).toContain(`> ${evidence}`);
});

test("code in a text keeps its characters", () => {
  const evidence = "`Map<string>` is\n```ts\nconst a = b<c>(`d`);\n```";
  expect(reportMarkdown(exploration, [finding("finding-1", { evidence })])).toContain(evidence.replace(/^/gm, "> "));
});

test("the overview orders open findings by rank, gain and complexity and leaves out what is settled or rejected", () => {
  const overview = overviewMarkdown(exploration, [
    finding("finding-1", { rank: "medium", gain: "high", complexity: "small" }),
    finding("finding-2", { gain: "medium", complexity: "small" }),
    finding("finding-3", { gain: "high", complexity: "high" }),
    finding("finding-4", { gain: "high", complexity: "small" }),
    finding("finding-5"),
    finding("finding-6", { status: "rejected" }),
    finding("finding-7", { resolution: "dropped", resolved_on: "2025-01-02", resolution_reason: "not wanted" }),
  ]);
  expect(overview.match(/^- \*\*\d+\*\*/gm)).toEqual(["- **4**", "- **3**", "- **2**", "- **5**", "- **1**"]);
  expect(overview).toContain("- finding-7: title of finding-7 (dropped on 2025-01-02: not wanted)");
});

test("the overview lists what waits for a judge, also a duplicate whose original was rejected", () => {
  const overview = overviewMarkdown(exploration, [
    finding("finding-1", { status: "rejected" }),
    finding("finding-2", { status: "duplicate", duplicate_of: "finding-1" }),
    finding("finding-3", { status: "proposed" }),
    finding("finding-4"),
    finding("finding-5", { status: "duplicate", duplicate_of: "finding-4" }),
  ]);
  expect(overview).toContain("5 found, 2 wait for a judge");
  expect(overview.match(/^- finding-\d+/gm)).toEqual(["- finding-2", "- finding-3"]);
});

test("the overview of a session lists only its findings and reads a duplicate against another session's original", () => {
  const findings = [
    finding("finding-1", { session: "other", status: "rejected" }),
    finding("finding-2", { session: "own", status: "duplicate", duplicate_of: "finding-1" }),
    finding("finding-3", { session: "own" }),
    finding("finding-4"),
  ];
  const overview = overviewMarkdown(exploration, findings, { sessions: ["own"] });
  expect(overview).toContain("2 found, 1 wait for a judge");
  expect(overview.match(/title of finding-\d+/g)).toEqual(["title of finding-3", "title of finding-2"]);
});

test("dollar signs outside code open no formula", () => {
  const settled = { resolution: "fixed", resolved_commit: "abc1234", resolved_on: "2025-01-02" } as const;
  const overview = overviewMarkdown(exploration, [
    finding("finding-1", { ...settled, resolution_reason: 'runs `wait "$pid" || status=$?` now' }),
    finding("finding-2", { title: "`$HOME` is read, $a and $b not" }),
  ]);
  expect(overview.replaceAll("`$HOME`", "")).not.toContain("$");
  expect(overview).toContain("`$HOME` is read, &#36;a and &#36;b not");
});
