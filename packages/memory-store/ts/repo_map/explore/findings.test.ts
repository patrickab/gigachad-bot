/**
 * Tests of ./findings.ts: which findings of a scout are taken, that a run's exploration is started once and then continued, and
 * which known findings a finder is given.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CODE_FINDINGS, type CodeFindings } from "agent-definitions/contracts";
import { addFindings, readFindings, resolveFindings, applyExplainerReport } from "memory-store/exploration";
import { MemoryStoreError, readAnswer } from "../../plugin-kit.ts";
import type { ResolvedStore } from "../store.ts";
import { explorationPath, FINDING_EXAMPLES, findingProposals, knownFindingsRules, openRunExploration } from "./findings.ts";

type CodeFinding = CodeFindings["findings"][number];

const ENTRY: CodeFinding = {
  title: "Lock leaks", category: "bug", impact: "high", area: "src/store", problem: "no `finally`",
  evidence: [{ file: "src/store/lock.ts", line: 42 }, { command: "ls *.lock", output: "a.lock" }],
};

describe("findingProposals", () => {
  test("takes a list, with and without a boundary, an empty one too", () => {
    const decouplingEntry = { ...ENTRY, category: "structure" as const, boundary: ["src/store", "src/routes"] };
    expect(findingProposals([ENTRY, decouplingEntry])).toEqual([{ ...ENTRY, boundary: [] }, decouplingEntry]);
    expect(findingProposals([])).toEqual([]);
  });

  test("takes the examples scouts are shown", () => {
    const { findings } = readAnswer(CODE_FINDINGS, { report: FINDING_EXAMPLES.join("\n"), answer: null });
    expect(findingProposals(findings)).toHaveLength(2);
  });

  const refused: [string, Partial<CodeFinding>, RegExp][] = [
    ["a boundary with one folder", { category: "structure", boundary: ["src/store"] }, /boundary/],
    ["a boundary on another category", { boundary: ["src/store", "src/routes"] }, /boundary/],
    ["a title of several lines", { title: "Lock\nleaks" }, /title/],
    ["a command without input or output", { evidence: [{ command: "ls *.lock" }] }, /evidence\[0\]/],
  ];
  test.each(refused)("refuses %s with its place, as no fault of the storage", (_case, fields, field) => {
    let refusal: unknown;
    try {
      findingProposals([ENTRY, { ...ENTRY, ...fields }]);
    } catch (error) {
      refusal = error;
    }
    expect(refusal).toBeInstanceOf(Error);
    expect(refusal).not.toBeInstanceOf(MemoryStoreError);
    expect((refusal as Error).message).toMatch(/^findings\[1\]/);
    expect((refusal as Error).message).toMatch(field);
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
    await addFindings(exploration, findingProposals([ENTRY]), "scout-1", options);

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
    await addFindings(first, findingProposals(titles.map((title) => ({ ...ENTRY, title }))), "scout-1", options);
    const duplicate = { id: "finding-2", outcome: "duplicate", reason: "Same.", duplicate_of: "finding-1" } as const;
    const run = { exploration: first, kind: "explain" as const, ids: [duplicate.id], commit: "abc1234" };
    await applyExplainerReport(run, { findings: [duplicate] }, "explainer", options);
    const resolution = { resolution: "fixed", commit: "abc1234", reason: "Fixed." } as const;
    await resolveFindings(first, ["finding-3"], resolution, "supervisor", options);
    const second = await openRunExploration(store, "second");
    await addFindings(second, findingProposals([ENTRY]), "scout-2", options);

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
