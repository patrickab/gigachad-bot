/** The tool `report_finding`: which categories an agent gets, what it is shown and which calls are refused. */
import { describe, expect, test } from "bun:test";

import { checkedCategories, checkedReport, findingCategories, reportFindingSpec, type FindingCategories } from "./report-tool.ts";

const REPOSITORY: FindingCategories = { speed: "Slow." };
const ADDITIONAL: FindingCategories = { wording: "Unclear text." };

describe("categories", () => {
  test.each([
    ["a chat gets the defaults", { isFactoryAgent: false }, ["security", "data-loss", "performance"]],
    ["a factory agent also gets friction and wish", { isFactoryAgent: true }, ["security", "data-loss", "performance", "friction", "wish"]],
    ["a repository's replace the defaults", { repository: REPOSITORY, isFactoryAgent: true }, ["speed"]],
    ["a role's are added", { repository: REPOSITORY, additional: ADDITIONAL, isFactoryAgent: true }, ["speed", "wording"]],
  ])("%s", (_, input, names) => {
    expect(Object.keys(findingCategories(input))).toEqual(names);
  });

  test.each([
    [{ repository: REPOSITORY, additional: REPOSITORY, isFactoryAgent: true }, /"speed".*categories_findings and.*_additional/],
    [{ additional: { friction: "Again." }, isFactoryAgent: true }, /"friction".*default categories and.*_additional/],
  ])("a name in both places is an error naming it", (input, message) => {
    expect(() => findingCategories(input)).toThrow(message);
  });

  test("the description and schema hold exactly the agent's categories", () => {
    const { description, parameters } = reportFindingSpec({ ...REPOSITORY, ...ADDITIONAL });

    expect(description.split("\n").slice(5)).toEqual(["speed: Slow.", "wording: Unclear text."]);
    expect(parameters).toMatchObject({ type: "object", properties: { category: { enum: ["speed", "wording"] } } });
  });
});

describe("a repository's categories_findings", () => {
  test("is a map of names to sentences", () => {
    expect(checkedCategories({ ...REPOSITORY, ...ADDITIONAL }, "here")).toEqual({ speed: "Slow.", wording: "Unclear text." });
  });

  test.each([
    ["an empty map", {}],
    ["a blank name", { ...REPOSITORY, " ": "A sentence." }],
    ["a blank sentence", { ...REPOSITORY, style: " " }],
    ["a sentence of another type", { style: 3 }],
    ["a list", ["style"]],
    ["no value", null],
  ])("is refused as %s, naming the place", (_, declared) => {
    expect(() => checkedCategories(declared, "factory.yaml: categories_findings")).toThrow(/^factory\.yaml: categories_findings must map/);
  });
});

describe("a call", () => {
  const call = {
    category: "speed",
    impact: "high",
    title: "The list loads slowly",
    problem: "Every opening waits.",
    evidence: [{ file: "src/list.ts", line: 3 }, { command: "time list", output: "9s" }],
  };

  test("is returned as a report", () => {
    expect(checkedReport(call, REPOSITORY)).toEqual(call as ReturnType<typeof checkedReport>);
  });

  test.each([
    [{ category: "security" }, /one of: speed$/],
    [{ impact: "low" }, /one of: critical, high, medium/],
    [{ title: " " }, /title is missing or blank/],
    [{ problem: undefined }, /problem is missing or blank/],
    [{ evidence: [] }, /evidence is missing/],
    [{ evidence: [{}] }, /either file or command/],
    [{ evidence: ["src/list.ts:3"] }, /either file or command/],
    [{ evidence: [{ command: "time list" }] }, /input, its output or both/],
    [{ evidence: [{ file: "/etc/passwd", line: 1 }] }, /relative to the repository/],
    [{ evidence: [{ file: "src/../../secret", line: 1 }] }, /relative to the repository/],
    [{ evidence: [{ file: "src/list.ts", line: 0 }] }, /whole number from 1/],
    [{ evidence: [{ file: "src/list.ts" }] }, /whole number from 1/],
  ])("is refused: %j", (change, message) => {
    expect(() => checkedReport({ ...call, ...change }, REPOSITORY)).toThrow(message);
  });
});
