/**
 * The reviewer child: an agent that sees the diff through `read_diff` and answers only with its verdict, its typed
 * handoff (`VERDICT_PARAMS`). One launch per review (`runReviewer`): a fresh thread revoked after its run. A thread
 * whose handoff misses the schema ended `failed`; one `parseVerdict` refuses goes back to it (`RoleLaunch.takeHandoff`).
 * - A verdict may list the UI checks run in the preview (a wave's final review only); they never decide approval, and a failed check without a
 *   screenshot path makes the whole verdict malformed
 * - A verdict may carry a `report` for the user (asked by a wave's final review only); it never decides approval
 * - The reviewer has no time limit: it runs until it answers or is cancelled
 * - It has a shell but never edits: a worktree it changed is put back and its verdict is void (`failed`)
 * - It runs as a read-only role child (`agents/role-child.ts`): slot, rate-limit rerun and agent record are there
 */
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { arr, bool, int, nullable, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";
import type { TaskDiff } from "../base/git.ts";
import { isAssistantEnd } from "../base/pi-events.ts";
import { runRoleChild, type RoleLaunch, type RoleRun } from "../agents/role-child.ts";
import { UI_CHECK_RESULTS, type AgentLaunch, type Finding, type Severity, type UiCheck, type UiCheckResult, type Usage } from "../answers.ts";
import type { GateData, ReviewStatus } from "../answers.ts";
import { addUsage, FactoryError, isRecord, NO_USAGE, piUsage } from "../base/util.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { diffPage, sections } from "./diff-pages.ts";

export const VERDICT_TOOL = "submit_verdict";
const SEVERITIES: readonly Severity[] = ["blocker", "major", "minor"];
const PATHS_MAX = 500;

/**
 * The patch as the committer's prompt holds it: every changed path first, then the patch cut at `maxChars`.
 * - The header list survives any cut, capped at `PATHS_MAX`
 * - A cut adds a marker naming, uncapped, the file the cut falls in (its left-out and total lines) and every later
 *   file with its section's line count, so its reader knows exactly what it has not seen
 */
export function reviewPatch(diff: Pick<TaskDiff, "paths" | "patch">, maxChars: number): string {
  const listed = diff.paths.slice(0, PATHS_MAX).map((path) => `- ${path}`);
  if (diff.paths.length > PATHS_MAX) listed.push(`- and ${diff.paths.length - PATHS_MAX} more`);
  const header = `Changed files (${diff.paths.length}):\n${listed.join("\n")}\n\n`;
  if (diff.patch.length <= maxChars) return header + diff.patch;
  return `${header}${diff.patch.slice(0, maxChars)}\n\n${cutMarker(diff.patch, maxChars)}`;
}

function lineCount(text: string): number {
  return text.endsWith("\n") ? text.split("\n").length - 1 : text.split("\n").length;
}

/** The marker after a patch cut at `maxChars`: what of the cut section and which later sections are left out. */
function cutMarker(patch: string, maxChars: number): string {
  const leftOut: string[] = [];
  let sectionStart = 0;
  for (const section of sections(patch)) {
    const sectionEnd = sectionStart + section.text.length;
    const totalLines = lineCount(section.text);
    if (sectionStart >= maxChars) {
      leftOut.push(`- ${section.path} (${totalLines} lines)`);
    } else if (sectionEnd > maxChars) {
      const completeLinesShown = section.text.slice(0, maxChars - sectionStart).split("\n").length - 1;
      leftOut.push(`- ${section.path} (${totalLines - completeLinesShown} of its ${totalLines} lines not shown)`);
    }
    sectionStart = sectionEnd;
  }
  return (
    `[PATCH TRUNCATED: ${patch.length - maxChars} more characters not shown.]\n` +
    `Left out of the patch:\n${leftOut.join("\n")}\n` +
    `Read these files in the worktree.\n`
  );
}

/** `read_diff`'s text of the diff file `json` (`{paths, patch}`): one part of it (`diffPage`), of only `paths` when given. */
export function readDiffText(json: string, paths?: readonly string[], part?: number): string {
  const diff = JSON.parse(json) as { paths: string[]; patch: string };
  if (diff.patch.trim() === "") return "Nothing changed since the tree you judged last.";
  return diffPage(diff, { paths, part });
}

/** The reviewer's answer format: `submit_verdict`'s parameters and a thread's output schema. */
export const VERDICT_PARAMS = obj({
  findings: arr(
    obj({
      file: str({ minLength: 1, description: "Path relative to the repository root" }),
      line: nullable(int(), { description: "Line in the new version of the file, null when no single line applies" }),
      severity: oneOf(["blocker", "major", "minor"], {
        description: "blocker: breaks the task or the build. major: a real bug or a missed requirement. Only these reject. minor: everything else; stored, it never rejects",
      }),
      text: str({ minLength: 1, description: "What breaks and why, one or two sentences" }),
      unchanged: opt(bool({ description: "true when this finding is that the file is missing from the change or unchanged: the factory checks it against the change's paths" })),
    }),
    { description: "Every problem found, an empty list when the change is fine" },
  ),
  report: opt(str({ description: "A report for the user in Markdown: only when the review asks for one" })),
  ui_checks: opt(
    arr(
      obj({
        check: str({ minLength: 1, description: "What was exercised in the preview: a UI check the review lists, under its name, or one you chose" }),
        result: oneOf([...UI_CHECK_RESULTS], { description: "passed, failed, or not_checked when it could not be run" }),
        screenshot: opt(str({ description: "Absolute path of the screenshot of a failing check: required when result is failed" })),
        detail: opt(str({ description: "What was seen, or why it was not checked" })),
      }),
      { description: "The UI checks run in the running preview; they never reject on their own: a failing one also needs a blocker finding" },
    ),
  ),
});
export type VerdictParams = Static<typeof VERDICT_PARAMS>;

/** The findings of a `submit_verdict` call, or a string that says what is wrong with `value`. */
export function parseFindings(value: unknown): Finding[] | string {
  if (!Array.isArray(value)) return "findings is not an array";
  const findings: Finding[] = [];
  for (const [index, raw] of value.entries()) {
    if (typeof raw !== "object" || raw === null) return `findings[${index}] is not an object`;
    const finding = raw as Record<string, unknown>;
    if (typeof finding.file !== "string" || finding.file === "") return `findings[${index}].file is not a string`;
    const line = finding.line ?? null;
    if (line !== null && !(typeof line === "number" && Number.isInteger(line))) return `findings[${index}].line is not an integer or null`;
    if (!SEVERITIES.includes(finding.severity as Severity)) return `findings[${index}].severity is not one of ${SEVERITIES.join(", ")}`;
    if (typeof finding.text !== "string" || finding.text === "") return `findings[${index}].text is not a string`;
    if (finding.unchanged !== undefined && typeof finding.unchanged !== "boolean") return `findings[${index}].unchanged is not a boolean`;
    const parsed: Finding = { file: finding.file, line, severity: finding.severity as Severity, text: finding.text };
    if (finding.unchanged === true) parsed.unchanged = true;
    findings.push(parsed);
  }
  return findings;
}

/** The UI checks of a verdict, or a string that says what is wrong with `value`; a failed check needs a screenshot. */
function parseUiChecks(value: unknown): UiCheck[] | string {
  if (!Array.isArray(value)) return "ui_checks is not an array";
  const checks: UiCheck[] = [];
  for (const [index, raw] of value.entries()) {
    const at = `ui_checks[${index}]`;
    if (!isRecord(raw)) return `${at} is not an object`;
    if (typeof raw.check !== "string" || raw.check === "") return `${at}.check is not a string`;
    if (!UI_CHECK_RESULTS.includes(raw.result as UiCheckResult)) return `${at}.result is not one of ${UI_CHECK_RESULTS.join(", ")}`;
    if (raw.screenshot !== undefined && typeof raw.screenshot !== "string") return `${at}.screenshot is not a string`;
    if (raw.detail !== undefined && typeof raw.detail !== "string") return `${at}.detail is not a string`;
    const result = raw.result as UiCheckResult;
    const hasScreenshot = typeof raw.screenshot === "string" && raw.screenshot.trim() !== "";
    if (result === "failed" && !hasScreenshot) return `${at} failed without a screenshot path`;
    const check: UiCheck = { check: raw.check, result };
    if (result === "failed") check.screenshot = raw.screenshot as string;
    if (typeof raw.detail === "string" && raw.detail !== "") check.detail = raw.detail;
    checks.push(check);
  }
  return checks;
}

/** A parsed verdict: `uiChecks` absent when the verdict lists none, `report` when it has none or an empty one. */
interface Verdict {
  findings: Finding[];
  uiChecks?: UiCheck[];
  report?: string;
}

/** A verdict in `submit_verdict`'s parameters (a thread's handoff has the same), or a string that says what is wrong with it. */
export function parseVerdict(value: unknown): Verdict | string {
  if (!isRecord(value)) return "the verdict is not an object";
  const findings = parseFindings(value.findings);
  if (typeof findings === "string") return findings;
  const verdict: Verdict = { findings };
  if (value.ui_checks !== undefined) {
    const uiChecks = parseUiChecks(value.ui_checks);
    if (typeof uiChecks === "string") return uiChecks;
    verdict.uiChecks = uiChecks;
  }
  if (value.report !== undefined) {
    if (typeof value.report !== "string") return "report is not a string";
    if (value.report.trim() !== "") verdict.report = value.report;
  }
  return verdict;
}

/** The usage of every assistant message of a run. */
function runUsage(run: RoleRun): Usage {
  return run.events.filter(isAssistantEnd).reduce<Usage>((sum, event) => addUsage(sum, piUsage((event.message as { usage?: unknown }).usage)), NO_USAGE);
}

/** Refuses a thread's handoff that is no valid verdict. */
function refuseInvalidVerdict(handoff: unknown): void {
  const verdict = parseVerdict(handoff);
  if (typeof verdict === "string") throw new FactoryError("invalid", verdict);
}

/** How a prompt tells the reviewer to finish. */
export const VERDICT_ENDING = "your verdict as your final answer: the findings object your output schema asks for";

export interface ReviewerRun {
  status: ReviewStatus;
  /** Empty unless `status` is `ok`. */
  findings: Finding[];
  /** The verdict's UI checks; empty unless `status` is `ok`. */
  uiChecks: UiCheck[];
  /** The verdict's report; absent unless `status` is `ok` and it gave one. */
  report?: string;
  sessionId: string | null;
  /** The launch it ran with. */
  agent: AgentLaunch;
  usage: Usage;
  wallMs: number;
  /** What the reviewer changed in its worktree (put back, `status` failed): paths, or that HEAD moved; empty: nothing. */
  edited: string[];
  /** Why its run ended `failed`. */
  error?: string;
}

export interface ReviewerLaunch extends RoleLaunch {
  /** The commit the reviewed change starts at: the reviewer's `FACTORY_BASE`. */
  base: string;
  diff: Pick<TaskDiff, "paths" | "patch">;
  /** The paths of the whole change under review against its base: checks a finding's `unchanged` claim. */
  changed: readonly string[];
  /** The diff file's name in `dir`, without `.diff.json`. */
  diffName: string;
}

/** One run of a reviewer child: the diff behind `read_diff`, the verdict its handoff. */
export async function runReviewer(input: ReviewerLaunch): Promise<ReviewerRun> {
  await mkdir(input.dir, { recursive: true });
  const diffFile = join(input.dir, `${input.diffName}.diff.json`);
  await writeFile(diffFile, JSON.stringify({ paths: input.diff.paths, patch: input.diff.patch }));
  const { kind, id } = input.caller;
  const workspaceValue: Record<string, string> = kind === "workspace" && id !== null ? { [AGENT_VALUE.reviewWorkspace]: id } : {};
  const values = { ...input.values, ...workspaceValue, [AGENT_VALUE.reviewDiff]: diffFile, [AGENT_VALUE.base]: input.base };
  const run = await runRoleChild("reviewer", { ...input, values, outputSchema: VERDICT_PARAMS, takeHandoff: refuseInvalidVerdict });
  if (run === null) return abortedRun(input.agent);
  const verdict = run.handoff === null ? null : parseVerdict(run.handoff);
  const isVerdict = verdict !== null && typeof verdict !== "string";
  // A cancelled or failed run never yields a verdict.
  let status: ReviewStatus = "ok";
  if (run.end.kind === "cancelled" || input.cancelled()) status = "aborted";
  else if (run.end.kind !== "settled" || run.edited.length > 0) status = "failed";
  else if (!isVerdict) status = "malformed";
  return {
    status,
    findings: status === "ok" && isVerdict ? checkedClaims(verdict.findings, input.changed) : [],
    uiChecks: status === "ok" && isVerdict ? (verdict.uiChecks ?? []) : [],
    ...(status === "ok" && isVerdict && verdict.report !== undefined ? { report: verdict.report } : {}),
    sessionId: input.sessionId,
    agent: input.agent,
    usage: runUsage(run),
    wallMs: run.durationMs,
    edited: run.edited,
    ...(run.end.kind === "failed" && run.end.error !== null ? { error: run.end.error } : {}),
  };
}

/** Downgrade to minor each claim that a file is missing or unchanged whose file is in fact in the change. */
function checkedClaims(findings: readonly Finding[], changed: readonly string[]): Finding[] {
  return findings.map((finding) => {
    const isFalseClaim = finding.unchanged === true && changed.includes(finding.file);
    if (!isFalseClaim) return finding;
    return { ...finding, severity: "minor", text: `${finding.text} (checked: ${finding.file} is in the change)` };
  });
}

function abortedRun(agent: AgentLaunch): ReviewerRun {
  return { status: "aborted", findings: [], uiChecks: [], sessionId: null, agent, usage: NO_USAGE, wallMs: 0, edited: [] };
}

/**
 * The prompt lines on the gates the reviewed state passed (each step's command, time and output tail, which names a
 * test step's files): the reviewer reads them instead of running them again.
 */
export function gatesSection(gates: GateData[]): string[] {
  if (gates.length === 0) return [];
  const steps = gates.flatMap((gate) => [`### ${gate.argv.join(" ")}: passed in ${Math.round(gate.durationMs / 1000)}s`, "", "```", gate.outputTail.trim(), "```", ""]);
  const once = "The tests above are not to be run again: your shell is for the code before the change, a search, or one test file to probe a suspected defect, once, through `factory borrow -- <command>` (your folder has no installed dependencies: it runs in a prepared one at the same commit).";
  return ["", "## The gates this state passed", "", ...steps, once];
}
