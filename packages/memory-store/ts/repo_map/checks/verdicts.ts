/** Reads the verdicts a checking scout answered by the contract `PAGE_VERDICTS`, checking their shape only. */
import { PAGE_VERDICTS, type PageVerdicts } from "agent-definitions/contracts";
import { readAnswer, type AgentAnswer } from "../../plugin-kit.ts";
import { findingProposals } from "../explore/findings.ts";
import type { PageVerdict, Verdicts } from "./types.ts";

type ClaimError = PageVerdicts["pages"][number]["errors"][number];

/** The root overview in an answer; the map's own path for it is "". */
const ROOT_IN_ANSWER = ".";

/** Throws an Error saying what is wrong with the answer. */
export function readVerdicts(given: AgentAnswer): Verdicts {
  const { pages, documentation, findings } = readAnswer(PAGE_VERDICTS, given);
  return {
    pages: pages.map(({ path, verdict, errors, absolutes }) => ({
      path: path === ROOT_IN_ANSWER ? "" : path,
      isCorrected: verdict === "corrected",
      errors: errors.map(recordedError),
      absolutes,
    })),
    wrongDocumentation: documentation.map(({ path, line, ...error }) => ({ place: { path, line }, ...recordedError(error) })),
    findings: findings === undefined ? null : findingProposals(findings),
  };
}

function recordedError({ claim, correction, kind, evidence }: ClaimError): PageVerdict["errors"][number] {
  return { claim, correction, errorKind: kind, evidence };
}
