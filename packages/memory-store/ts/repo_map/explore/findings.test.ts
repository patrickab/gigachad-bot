/** Tests of ./findings.ts: which findings lists are read, and that a run's exploration is started once and then continued. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { addFindings, readFindings } from "memory-store/exploration";
import { lastJsonBlock, objectAt } from "../populate/report-block.ts";
import type { ResolvedStore } from "../store.ts";
import { explorationPath, FINDINGS_FORM, findingsAt, openRunExploration } from "./findings.ts";

const ENTRY = {
  title: "Lock leaks", kind: "bug", area: "src/store", file: "src/store/lock.ts", line: 42, evidence: "no `finally`",
  proposed_change: "add a finally", expected_gain: "no blocked writes", added_complexity: "none", rank: "high",
};

describe("findingsAt", () => {
  test("reads a list, with and without a boundary, an empty one too", () => {
    const decouplingEntry = { ...ENTRY, kind: "structure", boundary: ["src/store", "src/routes"] };
    const proposals = [{ ...ENTRY, boundary: [] }, decouplingEntry] as ReturnType<typeof findingsAt>;
    expect(findingsAt([ENTRY, decouplingEntry], "findings")).toEqual(proposals);
    expect(findingsAt([], "findings")).toEqual([]);
  });

  test("reads the examples scouts are shown", () => {
    const example = objectAt(lastJsonBlock(FINDINGS_FORM.join("\n")), "the example");
    expect(findingsAt(example.findings, "findings")).toHaveLength(2);
  });

  const { evidence: _evidence, ...entryWithoutEvidence } = ENTRY;
  const refused: [string, unknown, RegExp][] = [
    ["a wrong kind", { ...ENTRY, kind: "typo" }, /kind/],
    ["a wrong rank", { ...ENTRY, rank: "low" }, /rank/],
    ["line 0", { ...ENTRY, line: 0 }, /line/],
    ["a line given as text", { ...ENTRY, line: "42" }, /line/],
    ["a blank field", { ...ENTRY, expected_gain: " \n" }, /expected_gain/],
    ["a missing field", entryWithoutEvidence, /evidence/],
    ["a boundary with one folder", { ...ENTRY, kind: "structure", boundary: ["src/store"] }, /boundary/],
    ["an unknown field", { ...ENTRY, effort: "small" }, /effort/],
    ["a verdict of its own", { ...ENTRY, status: "confirmed" }, /status/],
    ["an entry that is no object", "Lock leaks", /object/],
  ];
  test.each(refused)("refuses %s with its place", (_case, entry, field) => {
    const read = () => findingsAt([ENTRY, entry], "findings");
    expect(read).toThrow(/^findings\[1\]/);
    expect(read).toThrow(field);
  });

  test("refuses a value that is no list", () => {
    expect(() => findingsAt({}, "findings")).toThrow(/^findings is/);
  });
});

describe("the run's exploration", () => {
  let store: ResolvedStore;
  beforeEach(async () => {
    const root = await mkdtemp(join(tmpdir(), "repo-map-findings-"));
    store = { store: "shop", root, directory: join(root, "shop") };
  });
  afterEach(async () => {
    await rm(store.root!, { recursive: true, force: true });
  });

  test("is started once and continued with its findings", async () => {
    const options = { root: store.root };
    const exploration = await openRunExploration(store, "first");
    await addFindings(exploration, findingsAt([ENTRY], "findings"), "scout-1", options);

    expect(await openRunExploration(store, "first")).toBe(exploration);
    expect(await readFindings(exploration, options)).toMatchObject([ENTRY]);

    const otherExploration = await openRunExploration(store, "second");
    expect(await readFindings(otherExploration, options)).toEqual([]);
  });

  test.each(["", "a/b", "..", "two words"])("has no path for the name %p", (name) => {
    expect(() => explorationPath(store, name)).toThrow();
  });
});
