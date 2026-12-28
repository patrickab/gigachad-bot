/** Tests of ./verdicts.ts: how the answer of a checking scout becomes the records of the check pass, and which it refuses. */
import { describe, expect, test } from "bun:test";
import type { Verdicts } from "./types.ts";
import { readVerdicts } from "./verdicts.ts";

const EVIDENCE = [{ path: "src/a.ts", line: 3 }];
const ERROR = { claim: "It always locks.", correction: "It locks on writes.", kind: "absolute", evidence: EVIDENCE };
const READ_ERROR = { claim: ERROR.claim, correction: ERROR.correction, errorKind: "absolute" as const, evidence: EVIDENCE };
const CORRECTED_PAGE = { path: "src/a.ts", verdict: "corrected", errors: [ERROR], absolutes: [] };
const FINDING = {
  title: "Lock leaks", category: "bug", impact: "high" as const, area: "src", problem: "no `finally`", evidence: [{ file: "src/a.ts", line: 3 }],
};
const ABSOLUTE = { claim: "Only the store writes it.", search: "rg writeFile" };

const typed = (answer: unknown) => ({ report: "Done.", answer });

describe("readVerdicts", () => {
  const readable: [string, object, Verdicts][] = [
    [
      "a corrected page",
      { pages: [CORRECTED_PAGE], documentation: [] },
      { pages: [{ path: "src/a.ts", isCorrected: true, errors: [READ_ERROR], absolutes: [] }], wrongDocumentation: [], findings: null },
    ],
    [
      "the root overview, named '.'",
      { pages: [{ path: ".", verdict: "holds", errors: [], absolutes: [ABSOLUTE] }], documentation: [] },
      { pages: [{ path: "", isCorrected: false, errors: [], absolutes: [ABSOLUTE] }], wrongDocumentation: [], findings: null },
    ],
    [
      "wrong documentation",
      { pages: [], documentation: [{ path: "README.md", line: 22, ...ERROR }] },
      { pages: [], wrongDocumentation: [{ place: { path: "README.md", line: 22 }, ...READ_ERROR }], findings: null },
    ],
    [
      "findings",
      { pages: [], documentation: [], findings: [FINDING] },
      { pages: [], wrongDocumentation: [], findings: [{ ...FINDING, boundary: [] }] },
    ],
    ["an empty list of findings", { pages: [], documentation: [], findings: [] }, { pages: [], wrongDocumentation: [], findings: [] }],
  ];
  test.each(readable)("reads %s", (_case, answer, verdicts) => {
    expect(readVerdicts(typed(answer))).toEqual(verdicts);
  });

  const refused: [string, object, RegExp][] = [
    ["a value that breaks the contract", { pages: [{ ...CORRECTED_PAGE, verdict: "fine" }], documentation: [] }, /pages\.0\.verdict/],
    [
      "a finding that breaks a rule beyond it",
      { pages: [], documentation: [], findings: [FINDING, { ...FINDING, title: "Lock\nleaks" }] },
      /findings\[1\].*title/,
    ],
  ];
  test.each(refused)("refuses %s", (_case, answer, reason) => {
    expect(() => readVerdicts(typed(answer))).toThrow(reason);
  });
});
