/**
 * The reviewer child: an agent that sees the diff through `read_diff` and hands over its verdict with the contract
 * `SUBMIT_VERDICT`. One launch per review (`runReviewer`): a fresh thread revoked after its run. A run that settled
 * without an accepted verdict is `malformed`.
 * - A verdict says of each earlier finding it was given whether it is settled; one that is not stays among the run's
 *   findings, whole and with its old id
 * - A verdict may list the UI checks run in the preview (a wave's final review only); they never decide approval
 * - A verdict may carry a `report` for the user (asked by a wave's final review only); it never decides approval
 * - The reviewer has no time limit: it runs until it answers or is cancelled
 * - It has a shell but never edits: a worktree it changed is put back and its verdict is void (`failed`)
 * - It runs as a read-only role child (`agents/role-child.ts`): slot, rate-limit rerun and agent record are there
 */
import { isRejecting, SUBMIT_VERDICT, type EarlierFinding, type Finding, type FindingToSettle, type SubmitVerdict } from "agent-definitions/contracts";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import type { TaskDiff } from "../base/git.ts";
import { isAssistantEnd } from "../base/pi-events.ts";
import { checkOf, type HandOverId } from "../agents/hand-over.ts";
import { runRoleChild, type RoleLaunch, type RoleRun } from "../agents/role-child.ts";
import { UI_CHECK_RESULTS, type AgentLaunch, type UiCheck, type Usage } from "../answers.ts";
import type { GateData, ReviewStatus } from "../answers.ts";
import { addUsage, FactoryError, NO_USAGE, piUsage } from "../base/util.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { diffPage, sections } from "./diff-pages.ts";
import { acceptedFindingId, findingsToSettle, KEPT_SEVERITY } from "./findings.ts";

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

type SubmittedFinding = SubmitVerdict["findings"][number];
type SubmittedUiCheck = NonNullable<SubmitVerdict["ui_checks"]>[number];
// Fails the type check when a published result is missing in the contract; `uiCheckOf` fails it for the other direction.
UI_CHECK_RESULTS satisfies readonly SubmittedUiCheck["result"][];

const isBlank = (text: string | undefined): boolean => text === undefined || text.trim() === "";
const textOrNull = (text: string | undefined): string | null => (isBlank(text) ? null : text!);

/** What a review gives its check: the ids of the earlier findings it has to settle. */
export type SubmitVerdictGiven = { earlier: string[] };

/** What is wrong with the `named` ids, where each of `due` has to be named exactly once. */
function settlementFaults(named: readonly string[], due: readonly string[]): string[] {
  const validIds = due.length === 0 ? "you were given none: leave earlier out" : `the valid ids, each due once, are ${due.join(", ")}`;
  const missing = due.filter((id) => !named.includes(id));
  const unknown = named.filter((id) => !due.includes(id));
  const repeated = due.filter((id) => named.indexOf(id) !== named.lastIndexOf(id));
  return [
    ...missing.map((id) => `earlier: ${id} is missing; ${validIds}`),
    ...unknown.map((id) => `earlier: ${id} was not given; ${validIds}`),
    ...repeated.map((id) => `earlier: ${id} is named more than once; ${validIds}`),
  ];
}

/**
 * Each finding names its fix, a rejecting one also its failing scenario, each failed UI check its screenshot, and each
 * given earlier finding is named once.
 */
export const checkSubmitVerdict = checkOf(SUBMIT_VERDICT, ({ findings, earlier = [], ui_checks = [] }, { given }) => {
  // A review launched by a release before the earlier findings gives nothing.
  const { earlier: dueIds } = (given as SubmitVerdictGiven | null) ?? { earlier: [] };
  const earlierFaults = settlementFaults(earlier.map(({ finding }) => finding), dueIds);
  const findingFaults = findings.flatMap(({ severity, failing_scenario, fix }, index) => {
    const isScenarioMissing = isRejecting(severity) && isBlank(failing_scenario);
    return [
      ...(isScenarioMissing ? [`findings.${index}.failing_scenario: a ${severity} finding needs its failing scenario`] : []),
      ...(isBlank(fix) ? [`findings.${index}.fix: a finding needs its smallest fix`] : []),
    ];
  });
  const uiCheckFaults = ui_checks.flatMap(({ result, screenshot }, index) => {
    const isScreenshotMissing = result === "failed" && isBlank(screenshot);
    return isScreenshotMissing ? [`ui_checks.${index}.screenshot: a failed check needs the path of its screenshot`] : [];
  });
  const faults = [...findingFaults, ...earlierFaults, ...uiCheckFaults];
  if (faults.length > 0) throw new FactoryError("invalid", faults.join("; "));
});

/** The findings of the verdict accepted as `handOver`, each with its id. */
function acceptedFindings(handOver: HandOverId, submitted: readonly SubmittedFinding[]): Finding[] {
  return submitted.map(({ file, line, severity, claim, failing_scenario, fix, unchanged }, position) => ({
    id: acceptedFindingId(handOver, position),
    file,
    line,
    severity,
    claim,
    failing_scenario: textOrNull(failing_scenario),
    fix: textOrNull(fix),
    ...(unchanged === true ? { unchanged } : {}),
  }));
}

/** The given findings the verdict leaves open, as they are. */
function carriedOver(given: readonly Finding[], settlements: readonly EarlierFinding[]): Finding[] {
  const openIds = settlements.filter(({ is_settled }) => !is_settled).map(({ finding }) => finding);
  return given.filter(({ id }) => openIds.includes(id));
}

/** The check as it is recorded: its screenshot only when it failed, no blank detail. */
function uiCheckOf({ check, result, screenshot, detail }: SubmittedUiCheck): UiCheck {
  return { check, result, ...(result === "failed" ? { screenshot } : {}), ...(isBlank(detail) ? {} : { detail }) };
}

/** The usage of every assistant message of a run. */
function runUsage(run: RoleRun): Usage {
  return run.events.filter(isAssistantEnd).reduce<Usage>((sum, event) => addUsage(sum, piUsage((event.message as { usage?: unknown }).usage)), NO_USAGE);
}

/** How a prompt tells the reviewer to finish. */
export const VERDICT_ENDING = `a call of \`${SUBMIT_VERDICT.name}\`, which hands over your verdict, as the last thing you do`;

export interface ReviewerRun {
  status: ReviewStatus;
  /** What is open after the review: the new findings, then the carried-over ones with their old ids; empty unless `status` is `ok`. */
  findings: Finding[];
  /** What the reviewer said of the earlier findings; empty unless `status` is `ok`. */
  earlier: EarlierFinding[];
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
  /** The earlier findings the prompt tells of (`earlierFindingsSection`); those no ruling closed have to be settled. */
  earlier: readonly FindingToSettle[];
  /** The diff file's name in `dir`, without `.diff.json`. */
  diffName: string;
}

/** One run of a reviewer child: the diff behind `read_diff`, the verdict what it hands over. */
export async function runReviewer(input: ReviewerLaunch): Promise<ReviewerRun> {
  await mkdir(input.dir, { recursive: true });
  const diffFile = join(input.dir, `${input.diffName}.diff.json`);
  await writeFile(diffFile, JSON.stringify({ paths: input.diff.paths, patch: input.diff.patch }));
  const { kind, id } = input.caller;
  const workspaceValue: Record<string, string> = kind === "workspace" && id !== null ? { [AGENT_VALUE.reviewWorkspace]: id } : {};
  const values = { ...input.values, ...workspaceValue, [AGENT_VALUE.reviewDiff]: diffFile, [AGENT_VALUE.base]: input.base };
  const toSettle = findingsToSettle(input.earlier);
  const given: SubmitVerdictGiven = { earlier: toSettle.map(({ id }) => id) };
  const run = await runRoleChild("reviewer", { ...input, values, handOver: { contract: SUBMIT_VERDICT, expect: "required", given, check: checkSubmitVerdict } });
  if (run === null) return abortedRun(input.agent);
  const status = reviewStatus(run, input.cancelled());
  // Only an `ok` review yields its verdict.
  const accepted = status === "ok" && run.handOver.kind === "accepted" ? run.handOver : null;
  const verdict = accepted === null ? null : (accepted.value as SubmitVerdict);
  const newFindings = accepted === null ? [] : acceptedFindings(accepted.id, (accepted.value as SubmitVerdict).findings);
  const settlements = verdict?.earlier ?? [];
  return {
    status,
    findings: [...checkedClaims(newFindings, input.changed), ...carriedOver(toSettle, settlements)],
    earlier: settlements,
    uiChecks: (verdict?.ui_checks ?? []).map(uiCheckOf),
    ...(isBlank(verdict?.report) ? {} : { report: verdict?.report }),
    sessionId: input.sessionId,
    agent: input.agent,
    usage: runUsage(run),
    wallMs: run.durationMs,
    edited: run.edited,
    ...(run.end.kind === "failed" && run.end.error !== null ? { error: run.end.error } : {}),
  };
}

function reviewStatus({ end, edited, handOver }: RoleRun, isCancelled: boolean): ReviewStatus {
  if (end.kind === "cancelled" || isCancelled) return "aborted";
  if (end.kind !== "settled" || edited.length > 0) return "failed";
  return handOver.kind === "accepted" ? "ok" : "malformed";
}

/** Downgrade each claim that a file is missing or unchanged whose file is in fact in the change, so that it no longer rejects. */
function checkedClaims(findings: readonly Finding[], changed: readonly string[]): Finding[] {
  return findings.map((finding) => {
    const isFalseClaim = finding.unchanged === true && changed.includes(finding.file);
    if (!isFalseClaim) return finding;
    return { ...finding, severity: KEPT_SEVERITY, claim: `${finding.claim} (checked: ${finding.file} is in the change)` };
  });
}

function abortedRun(agent: AgentLaunch): ReviewerRun {
  return { status: "aborted", findings: [], earlier: [], uiChecks: [], sessionId: null, agent, usage: NO_USAGE, wallMs: 0, edited: [] };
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
