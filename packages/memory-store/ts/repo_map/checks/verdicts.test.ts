/** Tests of ./verdicts.ts: which reports are read into verdicts, and which are refused with what reason. */
import { describe, expect, test } from "bun:test";
import type { Verdicts } from "./types.ts";
import { parseVerdicts } from "./verdicts.ts";

const EVIDENCE = [{ path: "src/a.ts", line: 3 }];
const ERROR = { claim: "It always locks.", correction: "It locks on writes.", kind: "absolute", evidence: EVIDENCE };
const READ_ERROR = { claim: ERROR.claim, correction: ERROR.correction, errorKind: "absolute" as const, evidence: EVIDENCE };
const CORRECTED_PAGE = { path: "src/a.ts", verdict: "corrected", errors: [ERROR], absolutes: [] };
const FINDING = {
  title: "Lock leaks", kind: "bug" as const, area: "src", file: "src/a.ts", line: 3, evidence: "no `finally`",
  proposed_change: "add a finally", expected_gain: "no blocked writes", added_complexity: "none", rank: "high" as const,
};
const ABSOLUTE = { claim: "Only the store writes it.", search: "rg writeFile" };

const fenced = (text: string, language = "json"): string => `\`\`\`${language}\n${text}\n\`\`\``;
const reportOf = (block: unknown): string => fenced(JSON.stringify(block, null, 2));
const reportOfPage = (page: unknown): string => reportOf({ pages: [page], documentation: [] });

describe("parseVerdicts", () => {
  const readable: [string, string, Verdicts][] = [
    [
      "a block after prose and other fenced blocks",
      ["RESULT: done", fenced('{"pages": "an example"}'), fenced("const a = 1;", "ts"), reportOfPage(CORRECTED_PAGE), "MEMORY: src/a.ts"].join("\n\n"),
      { pages: [{ path: "src/a.ts", isCorrected: true, errors: [READ_ERROR], absolutes: [] }], wrongDocumentation: [], findings: null },
    ],
    [
      "the root overview, named '.'",
      reportOfPage({ path: ".", verdict: "holds", errors: [], absolutes: [ABSOLUTE] }),
      { pages: [{ path: "", isCorrected: false, errors: [], absolutes: [ABSOLUTE] }], wrongDocumentation: [], findings: null },
    ],
    [
      "wrong documentation",
      reportOf({ pages: [], documentation: [{ path: "README.md", line: 22, ...ERROR }] }),
      { pages: [], wrongDocumentation: [{ place: { path: "README.md", line: 22 }, ...READ_ERROR }], findings: null },
    ],
    [
      "findings",
      reportOf({ pages: [], documentation: [], findings: [FINDING] }),
      { pages: [], wrongDocumentation: [], findings: [{ ...FINDING, boundary: [] }] },
    ],
    ["an empty list of findings", reportOf({ pages: [], documentation: [], findings: [] }), { pages: [], wrongDocumentation: [], findings: [] }],
  ];
  test.each(readable)("reads %s", (_case, report, verdicts) => {
    expect(parseVerdicts(report)).toEqual(verdicts);
  });

  const refused: [string, string, RegExp][] = [
    ["a report without a json block", `Done.\n${fenced("pages", "text")}`, /no fenced json block/],
    ["a block cut off before its end", '```json\n{ "pages": [', /not closed/],
    ["broken JSON", fenced('{ "pages": [ }'), /no valid JSON/],
    ["a block without pages", reportOf({ documentation: [] }), /pages is missing/],
    ["an unknown verdict", reportOfPage({ ...CORRECTED_PAGE, verdict: "fine" }), /pages\[0\]\.verdict is "fine"/],
    ["an unknown error kind", reportOfPage({ ...CORRECTED_PAGE, errors: [{ ...ERROR, kind: "typo" }] }), /errors\[0\]\.kind is "typo"/],
    ["an error without evidence", reportOfPage({ ...CORRECTED_PAGE, errors: [{ ...ERROR, evidence: [] }] }), /errors\[0\]\.evidence is empty/],
    ["evidence on line 0", reportOfPage({ ...CORRECTED_PAGE, errors: [{ ...ERROR, evidence: [{ path: "src/a.ts", line: 0 }] }] }), /evidence\[0\]\.line is 0/],
    ["a faulty finding", reportOf({ pages: [], documentation: [], findings: [FINDING, { ...FINDING, rank: "low" }] }), /findings\[1\].*rank/],
  ];
  test.each(refused)("refuses %s", (_case, report, reason) => {
    expect(() => parseVerdicts(report)).toThrow(reason);
  });
});
