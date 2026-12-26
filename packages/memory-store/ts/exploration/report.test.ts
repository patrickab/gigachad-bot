/** The report's grouping and counts, and that no model-written text reaches past its own finding. */
import { expect, test } from "bun:test";
import type { Exploration, Finding } from "./records.ts";
import { overviewMarkdown, reportMarkdown } from "./report.ts";

const written = { seq: 1, at: "2026-01-01T00:00:00.000Z", by: "finder" };
const exploration: Exploration = {
  ...written, id: "exploration-1", goal: "Find bugs", yardstick: "A user notices it", repository: "shop", clean_up_requested_on: "",
};

function finding(id: string, fields: Partial<Finding> = {}): Finding {
  return {
    ...written,
    id,
    title: `title of ${id}`,
    category: "bug",
    impact: "high",
    area: "cart",
    problem: "the total is wrong",
    evidence: [{ file: "src/cart.ts", line: 7 }],
    proposed_change: "",
    expected_gain: "",
    added_complexity: "",
    boundary: [],
    status: "confirmed",
    status_reason: "reproduced",
    gain: null,
    complexity: null,
    duplicate_of: "",
    session: "",
    chat: "",
    task: "",
    wave: "",
    plan: "",
    commit: "",
    sightings: [],
    imported_from: "",
    resolution: null,
    resolved_commit: "",
    resolved_on: "",
    resolution_reason: "",
    closed_by: null,
    explanation: null,
    explain_failures: [],
    reopened_on: "",
    checked_on: "",
    ...fields,
  };
}

/** The report's own headings as a Markdown parser sees them; those inside a quoted text are not among them. */
function headings(markdown: string): string[] {
  const html = Bun.markdown.html(markdown).replace(/<blockquote>.*?<\/blockquote>/gs, "");
  return [...html.matchAll(/<h([1-6])>(.*?)<\/h\1>/gs)].map(([, level, title]) => `${"#".repeat(Number(level))} ${title}`);
}

test("confirmed findings are grouped by impact in the fixed order, then by area", () => {
  const report = reportMarkdown(exploration, [
    finding("finding-1", { impact: "medium" }),
    finding("finding-2", { impact: "critical", area: "search" }),
    finding("finding-3", { impact: "critical", area: "cart" }),
    finding("finding-4", { impact: "critical", area: "search" }),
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

test("confirmed findings about the same folders stand under one boundary with their impact, the highest first", () => {
  const decoupling = (id: string, impact: Finding["impact"], ...boundary: string[]) => finding(id, { category: "structure", impact, boundary });
  const report = reportMarkdown(exploration, [
    decoupling("finding-1", "medium", "src/store", "src/routes"),
    decoupling("finding-2", "critical", "src/routes", "src/store"),
    decoupling("finding-3", "high", "src/routes-old", "src/store"),
    decoupling("finding-4", "high", "src/store", "src/routes/api"),
    finding("finding-5", { category: "map error" }),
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
  expect(report.match(/(?<=^- Impact: ).*$/gm)).toEqual(["critical", "medium", "high", "high"]);
});

test("a report without a confirmed boundary has no section for decoupling", () => {
  const proposed = finding("finding-2", { category: "structure", boundary: ["src/store", "src/routes"], status: "proposed" });
  expect(headings(reportMarkdown(exploration, [finding("finding-1"), proposed]))).not.toContain("## Decoupling");
});

test("confirmed map errors stand in a section of their own after the impacts", () => {
  const codeFinding = finding("finding-2", { impact: "medium" });
  const rejected = finding("finding-3", { category: "map error", status: "rejected" });
  const report = reportMarkdown(exploration, [finding("finding-1", { category: "map error", impact: "critical" }), codeFinding, rejected]);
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
  finding("finding-4", { category: "map error", ...fixed }),
  finding("finding-5", { category: "structure", boundary: ["src/a", "src/b"], ...fixed }),
  finding("finding-6"),
  finding("finding-7", { status: "proposed" }),
];

test("by default resolved findings and their duplicates are in no section but counted per category", () => {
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
])("%s in a text leaves the later headings intact", (_name, hostileText) => {
  const evidence = [{ command: hostileText, input: hostileText, output: hostileText }];
  const hostile = finding("finding-1", { problem: hostileText, evidence, proposed_change: hostileText, status_reason: hostileText });
  const later = [finding("finding-2", { area: "search" }), finding("finding-3", { status: "rejected", evidence, status_reason: hostileText })];
  const report = reportMarkdown({ ...exploration, goal: hostileText }, [hostile, ...later]);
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
  const problem = "[a](https://a.b/c) and [d][e] call `Map<string>`";
  expect(reportMarkdown(exploration, [finding("finding-1", { problem })])).toContain(`> ${problem}`);
});

test("code in a text keeps its characters", () => {
  const problem = "`Map<string>` is\n```ts\nconst a = b<c>(`d`);\n```";
  expect(reportMarkdown(exploration, [finding("finding-1", { problem })])).toContain(problem.replace(/^/gm, "> "));
});

test("the report shows a finding's files and commands, the output as code, and an old finding's proposed change", () => {
  const evidence = [{ file: "src/cart.ts", line: 7 }, { command: "cart --sum", input: "", output: "total <0>\n```" }];
  const report = reportMarkdown(exploration, [finding("finding-1", { evidence }), finding("finding-2", { proposed_change: "sum the items" })]);
  const [newFinding, oldFinding] = report.split("#### finding-").slice(1);
  expect(newFinding).toContain("- Evidence: `src/cart.ts:7`, `cart --sum`\n");
  expect(newFinding).toContain("**Output** of `cart --sum`\n\n> ````\n> total <0>\n> ```\n> ````");
  expect(newFinding).not.toContain("Proposed change");
  expect(oldFinding).toContain("**Proposed change**\n\n> sum the items");
});

test("report and overview show a finding with an unknown category, a command and no area, and an imported one without evidence", () => {
  const findings = [
    finding("finding-1", { category: "friction", area: "", evidence: [{ command: "git status", output: "slow" }] }),
    finding("finding-2", { evidence: [], imported_from: "note-1" }),
  ];
  expect(headings(reportMarkdown(exploration, findings))).toContain("### No area");
  const overview = overviewMarkdown(exploration, findings);
  expect(headings(overview)).toEqual(["# Findings", "## Open (2)", "### bug (1)", "#### high", "### friction (1)", "#### high"]);
  expect(overview).toContain("- **1** title of finding-1 (`git status`)");
  expect(overview).toMatch(/^- \*\*2\*\* title of finding-2$/m);
});

test("the overview orders open findings by impact, gain and complexity and leaves out what is settled or rejected", () => {
  const overview = overviewMarkdown(exploration, [
    finding("finding-1", { impact: "medium", gain: "high", complexity: "small" }),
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

test("the overview lists what is not checked yet, also a duplicate whose original was rejected", () => {
  const overview = overviewMarkdown(exploration, [
    finding("finding-1", { status: "rejected" }),
    finding("finding-2", { status: "duplicate", duplicate_of: "finding-1" }),
    finding("finding-3", { status: "proposed" }),
    finding("finding-4"),
    finding("finding-5", { status: "duplicate", duplicate_of: "finding-4" }),
  ]);
  expect(overview).toContain("5 found, 2 not checked yet");
  expect(overview.match(/^- finding-\d+/gm)).toEqual(["- finding-2", "- finding-3"]);
});

test("the overview of a session lists only the findings it recorded or saw again and reads a duplicate against another session's original", () => {
  const findings = [
    finding("finding-1", { session: "other", status: "rejected" }),
    finding("finding-2", { session: "own", status: "duplicate", duplicate_of: "finding-1" }),
    finding("finding-3", { session: "own" }),
    finding("finding-4"),
    finding("finding-5", { session: "other", sightings: [{ session: "third", chat: "own", task: "", date: "2026-01-01T00:00:00.000Z" }] }),
  ];
  const overview = overviewMarkdown(exploration, findings, { sessions: ["own"] });
  expect(overview).toContain("3 found, 1 not checked yet");
  expect(overview.match(/title of finding-\d+/g)).toEqual(["title of finding-3", "title of finding-5", "title of finding-2"]);
});

test("the overview lists what the explainer closed with its reason and shows an old judge's verdict as before", () => {
  const byExplainer = { closed_by: "explainer", resolved_commit: "abc1234", resolved_on: "2026-02-03" } as const;
  const overview = overviewMarkdown(exploration, [
    finding("finding-1", { status: "rejected", status_reason: "the caller checks it", closed_by: "explainer" }),
    finding("finding-2", { ...byExplainer, resolution: "dropped", resolution_reason: "gains nothing" }),
    finding("finding-3", { ...byExplainer, resolution: "fixed", resolution_reason: "guarded now" }),
    finding("finding-4", { status: "rejected", status_reason: "judged away" }),
    finding("finding-5", { gain: "high", complexity: "small" }),
  ]);
  expect(overview).toContain("- finding-1: title of finding-1 (not real, closed by the explainer: the caller checks it)");
  expect(overview).toContain("- finding-2: title of finding-2 (dropped by the explainer at abc1234 on 2026-02-03: gains nothing)");
  expect(overview).toContain("- finding-3: title of finding-3 (fixed by the explainer at abc1234 on 2026-02-03: guarded now)");
  expect(overview).not.toContain("judged away");
  expect(overview).toContain("3 confirmed, 2 rejected");
  expect(overview).toContain("- **5** title of finding-5 (gain high, complexity small, `src/cart.ts:7`)\n");
});

test("report and overview show an explanation, and that a finding could not be explained", () => {
  const explanation = {
    problem: "the sum is wrong", impact: "every buyer", recommended: 1, recommendation: "it is small",
    solutions: [{ title: "Rewrite", description: "all anew", effort: "high" }, { title: "Add it up", description: "sum the items", effort: "small" }],
  } as const;
  const failures = [{ date: "2026-01-01T00:00:00.000Z", reason: "no answer" }, { date: "2026-01-02T00:00:00.000Z", reason: "timed out" }];
  const findings = [
    finding("finding-1", { explanation: { ...explanation, solutions: [...explanation.solutions] } }),
    finding("finding-2", { status: "proposed", explain_failures: failures }),
  ];
  const report = reportMarkdown(exploration, findings);
  expect(report).toContain("> the sum is wrong");
  expect(report).toContain("- Solution 2 (recommended, effort small): **Add it up** – sum the items");
  const overview = overviewMarkdown(exploration, findings);
  expect(overview).toContain("  - Recommended: Add it up (effort small)");
  expect(overview).toContain("- finding-2: title of finding-2 (Could not be explained: timed out)");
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
