/**
 * Tests of ./findings.ts: which findings lists are read, that a run's exploration is started once and then continued, and
 * which known findings a finder is given.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { addFindings, readFindings, resolveFindings, applyExplainerReport } from "memory-store/exploration";
import { lastJsonBlock, objectAt } from "../scouting/report-block.ts";
import type { ResolvedStore } from "../store.ts";
import { explorationPath, FINDINGS_FORM, findingsAt, knownFindingsRules, openRunExploration } from "./findings.ts";

const ENTRY = {
  title: "Lock leaks", category: "bug", impact: "high" as const, area: "src/store", problem: "no `finally`",
  evidence: [{ file: "src/store/lock.ts", line: 42 }, { command: "ls *.lock", output: "a.lock" }],
};

describe("findingsAt", () => {
  test("reads a list, with and without a boundary, an empty one too", () => {
    const decouplingEntry = { ...ENTRY, category: "structure", boundary: ["src/store", "src/routes"] };
    expect(findingsAt([ENTRY, decouplingEntry], "findings")).toEqual([{ ...ENTRY, boundary: [] }, decouplingEntry]);
    expect(findingsAt([], "findings")).toEqual([]);
  });

  test("reads the examples scouts are shown", () => {
    const example = objectAt(lastJsonBlock(FINDINGS_FORM.join("\n")), "the example");
    expect(findingsAt(example.findings, "findings")).toHaveLength(2);
  });

  const { evidence: _evidence, ...entryWithoutEvidence } = ENTRY;
  const refused: [string, unknown, RegExp][] = [
    ["a category no scout was asked for", { ...ENTRY, category: "typo" }, /category/],
    ["a wrong impact", { ...ENTRY, impact: "low" }, /impact/],
    ["no area", { ...ENTRY, area: undefined }, /area/],
    ["a blank area", { ...ENTRY, area: " " }, /area/],
    ["a blank field", { ...ENTRY, problem: " \n" }, /problem/],
    ["no evidence", entryWithoutEvidence, /evidence/],
    ["an empty list of evidence", { ...ENTRY, evidence: [] }, /evidence/],
    ["a line given as text", { ...ENTRY, evidence: [{ file: "src/store/lock.ts", line: "42" }] }, /evidence\[0\].*line/],
    ["a proposed change", { ...ENTRY, proposed_change: "add a finally" }, /proposed_change/],
    ["a boundary with one folder", { ...ENTRY, category: "structure", boundary: ["src/store"] }, /boundary/],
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

  const deliveredList = () => readFile(join(store.root!, "known-findings.txt"), "utf8");

  test("finders get the findings of all explorations without duplicates, with verdict and resolution", async () => {
    const options = { root: store.root };
    const first = await openRunExploration(store, "first");
    const titles = ["Lock leaks", "Lock leaks again", "Cache grows"];
    await addFindings(first, findingsAt(titles.map((title) => ({ ...ENTRY, title })), "findings"), "scout-1", options);
    const duplicate = { id: "finding-2", outcome: "duplicate", reason: "Same.", duplicate_of: "finding-1" } as const;
    const run = { exploration: first, kind: "explain" as const, ids: [duplicate.id], commit: "abc1234" };
    await applyExplainerReport(run, { findings: [duplicate] }, "explainer", options);
    const resolution = { resolution: "fixed", commit: "abc1234", reason: "Fixed." } as const;
    await resolveFindings(first, ["finding-3"], resolution, "supervisor", options);
    const second = await openRunExploration(store, "second");
    await addFindings(second, findingsAt([ENTRY], "findings"), "scout-2", options);

    const rules = await knownFindingsRules(store, store.root!);

    expect(rules.join("\n")).toContain(join(store.root!, "known-findings.txt"));
    expect((await deliveredList()).trimEnd().split("\n")).toEqual([
      "src/store/lock.ts:42, ls *.lock | bug | Lock leaks | first finding-1 | proposed",
      "src/store/lock.ts:42, ls *.lock | bug | Cache grows | first finding-3 | proposed | fixed at abc1234",
      "src/store/lock.ts:42, ls *.lock | bug | Lock leaks | second finding-1 | proposed",
    ]);
  });

  test("finders are told nothing while no exploration has a finding", async () => {
    expect(await knownFindingsRules(store, store.root!)).toEqual([]);
    await openRunExploration(store, "first");

    expect(await knownFindingsRules(store, store.root!)).toEqual([]);
    await expect(deliveredList()).rejects.toThrow();
  });

  test("an exploration that cannot be read fails with its name", async () => {
    await mkdir(join(store.directory, "explorations", "broken"), { recursive: true });

    await expect(knownFindingsRules(store, store.root!)).rejects.toThrow("shop/explorations/broken");
  });
});
