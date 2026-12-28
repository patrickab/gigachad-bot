/** The home of review findings: their ids, reading recorded ones of any form, and their texts. */
import { expect, test } from "bun:test";
import type { Finding } from "agent-definitions/contracts";
import { acceptedFindingId, answeredFinding, findingText, readFindings, rejectingText } from "./findings.ts";

const older = { file: "src/a.ts", line: 3, severity: "major", text: "it fails\nwhen empty" };
const whole: Finding = {
  id: "1a2b3c4d",
  file: "src/a.ts",
  line: 3,
  severity: "high",
  claim: "the claim\nits second line",
  failing_scenario: "an empty list",
  fix: "return early",
};

test("the id of an accepted finding is the same when the acceptance repeats and differs over positions and verdicts", () => {
  expect(acceptedFindingId("hand-over-1", 0)).toBe(acceptedFindingId("hand-over-1", 0));
  const ids = [acceptedFindingId("hand-over-1", 0), acceptedFindingId("hand-over-1", 1), acceptedFindingId("hand-over-2", 0)];
  expect(new Set(ids).size).toBe(3);
});

test("a recorded finding of the old form is read with its text as claim and one id per round and position", () => {
  const [first, second] = readFindings(1, [older, older]);
  expect(first).toEqual({ id: expect.any(String), file: "src/a.ts", line: 3, severity: "high", claim: older.text, failing_scenario: null, fix: null });
  expect(readFindings(1, [structuredClone(older)])[0]!.id).toBe(first!.id);
  const [ofNextRound] = readFindings(2, [older]);
  expect(new Set([first!.id, second!.id, ofNextRound!.id]).size).toBe(3);
});

test("an older name of a severity is read as today's, and the id is the one the recorded name gave", () => {
  const recorded = ["blocker", "major", "minor"].map((severity) => ({ ...older, severity }));
  expect(readFindings(1, recorded).map((finding) => finding.severity)).toEqual(["critical", "high", "medium"]);
  expect(readFindings(1, [older])[0]!.id).toBe("3a6122f1");
});

test("a finding read once is read again unchanged, whatever the round", () => {
  const read = readFindings(1, [{ ...older, unchanged: true }, whole]);
  expect(read[0]!.unchanged).toBe(true);
  expect(readFindings(2, read)).toEqual(read);
});

test("a severity that never was one is refused", () => {
  expect(() => readFindings(1, [{ ...older, severity: "nitpick" }])).toThrow("nitpick");
});

test("the text of a finding holds its id, severity, place, claim, scenario and fix", () => {
  const text = findingText(whole);
  const parts = ["1a2b3c4d", "high", "src/a.ts:3", "the claim", "its second line", "an empty list", "return early"];
  expect(parts.filter((part) => !text.includes(part))).toEqual([]);
});

test("the rejecting text leaves out what does not reject", () => {
  const text = rejectingText([whole, { ...whole, severity: "medium", claim: "a matter of style" }]);
  expect([text.includes("the claim"), text.includes("a matter of style")]).toEqual([true, false]);
});

test("the published text holds claim, scenario and fix; of an old record it is unchanged", () => {
  const { text } = answeredFinding(whole);
  expect([whole.claim, "an empty list", "return early"].filter((part) => !text.includes(part))).toEqual([]);
  expect(answeredFinding(readFindings(1, [older])[0]!).text).toBe(older.text);
});
