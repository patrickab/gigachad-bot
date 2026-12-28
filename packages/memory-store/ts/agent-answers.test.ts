import { describe, expect, test } from "bun:test";
import { FINDING_OUTCOMES } from "agent-definitions/contracts";
import { readAnswer } from "./agent-answers.ts";

const outcome = (id: string) => ({ id, outcome: "fixed", reason: "src/a.ts:1 handles it now" });
const block = (value: unknown): string => ["```json", JSON.stringify(value), "```"].join("\n");

describe("readAnswer", () => {
  test("prefers the typed value to a block in the report", () => {
    const report = block({ findings: [outcome("finding-1")] });
    const answer = { findings: [outcome("finding-2")] };
    expect(readAnswer(FINDING_OUTCOMES, { report, answer })).toEqual({ findings: [outcome("finding-2")] } as never);
  });

  test("without one reads the last json block and drops unknown fields", () => {
    const report = [
      block({ findings: [outcome("finding-1")] }),
      "Then:",
      block({ findings: [{ ...outcome("finding-2"), extra: true }], note: "x" }),
    ].join("\n");
    expect(readAnswer(FINDING_OUTCOMES, { report, answer: null })).toEqual({ findings: [outcome("finding-2")] } as never);
  });

  test("reads null in an optional field of an outcome", () => {
    const given = { ...outcome("finding-1"), duplicate_of: null, gain: null, complexity: null, impact: null, explanation: null };
    expect(readAnswer(FINDING_OUTCOMES, { report: "", answer: { findings: [given] } })).toEqual({ findings: [given] } as never);
  });

  test.each([
    ["missing", "No block here", "no fenced json block"],
    ["unclosed", "```json\n{}", "not closed"],
    ["unparsable", "```json\n{\n```", "no valid JSON"],
    ["unfitting", block({ findings: [{ ...outcome("finding-1"), reason: " " }] }), "findings.0.reason"],
  ])("throws a plain Error naming the fault of a %s block", (_name, report, fault) => {
    const read = () => readAnswer(FINDING_OUTCOMES, { report, answer: null });
    expect(read).toThrow(fault);
    expect(read).toThrow(expect.objectContaining({ name: "Error" }));
  });
});
