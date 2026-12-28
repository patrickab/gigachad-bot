// The way of a workspace's work into its target as a chain of steps: Review and Fix, as many rounds as it took, Merge, Full run.
import { SEVERITIES } from "@/lib/domain/severities"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { LANDING_FAILURES } from "./threadWorkspace"
import { clockLabel, progressLabel } from "./WorkspaceProgress"

export type ReviewRound = ThreadWorkspace["review_rounds"][number]
export type ReviewFinding = ReviewRound["findings"][number]

/** `running` is an agent at work, `merging` gates and the merge itself, `failed` needs the user. */
export type StepState = "waiting" | "running" | "merging" | "done" | "failed"

interface StepBase {
  key: string
  name: string
  state: StepState
  /** What came out or happens now, in a few words. */
  note: string
  took: string | null
}
export interface RoundStep extends StepBase {
  kind: "review" | "fix"
  round: ReviewRound
  /** The findings that wait for the user's decision; none once the round is over. */
  undecidedIds: string[]
}
export interface OtherStep extends StepBase { kind: "next-review" | "merge" | "full-run" }
export type WorkspaceStep = RoundStep | OtherStep

const SHORT_COMMIT_LENGTH = 7

function tookBetween(start: string | null | undefined, end: string | null | undefined): string | null {
  return start && end ? clockLabel(Date.parse(end) - Date.parse(start)) : null
}

function reviewNote({ state, verdict, findings }: ReviewRound, needsDecision: boolean): string {
  if (state === "running") return ""
  if (state === "failed") return "Could not run"
  const counts = SEVERITIES.flatMap((severity) => {
    const count = findings.filter((finding) => finding.severity === severity).length
    return count > 0 ? [`${count} ${severity}`] : []
  })
  if (verdict === "approve") return ["Approved", ...counts].join(", ")
  if (needsDecision) counts.push("needs your decision")
  return counts.join(", ") || "Changes requested"
}

const ANSWER_NAMES = [["fixed", "fixed"], ["rejected", "rejected"], ["left_open", "open"]] as const

function fixNote({ fix, findings }: ReviewRound): string {
  if (!fix) return ""
  const counts = ANSWER_NAMES.flatMap(([answer, name]) => {
    const count = findings.filter((finding) => finding.answer === answer).length
    return count > 0 ? [`${count} ${name}`] : []
  })
  return counts.join(", ")
}

/** `isFollowedByNextStep`: a later review or the merge came after the round, so neither its fix nor a decision on it is awaited any more. */
function roundSteps(round: ReviewRound, isFollowedByNextStep: boolean, isAgentWorking: boolean): RoundStep[] {
  const undecidedIds = isFollowedByNextStep ? [] : round.findings.filter((finding) => finding.is_disputed).map(({ id }) => id)
  const review: RoundStep = {
    key: `review-${round.number}`, kind: "review", name: "Review", round, undecidedIds, note: reviewNote(round, undecidedIds.length > 0), took: tookBetween(round.started_at, round.ended_at),
    state: round.state === "failed" ? "failed" : round.state,
  }
  const needsFix = round.state === "done" && round.verdict === "changes"
  if (!needsFix && !round.fix) return [review]
  const state = round.fix || isFollowedByNextStep ? "done" : isAgentWorking ? "running" : "waiting"
  return [review, { key: `fix-${round.number}`, kind: "fix", name: "Fix", round, undecidedIds, state, note: fixNote(round), took: tookBetween(round.ended_at, round.fixed_at) }]
}

function mergeState(workspace: ThreadWorkspace): Pick<OtherStep, "state" | "note"> {
  const { state, last_land: landing, follow_up: followUp, gate_progress: progress } = workspace
  if (state === "landing") return { state: "merging", note: progress ? progressLabel(progress) : "Starting" }
  if (landing?.ok) return { state: "done", note: landing.detail ? "Some work was left" : landing.commit?.slice(0, SHORT_COMMIT_LENGTH) ?? "" }
  if (followUp?.kind === "fix") {
    // A server older than this app sends no `max_attempts`
    const limit = followUp.max_attempts ? ` of ${followUp.max_attempts}` : ""
    return { state: "running", note: `Agent fixes it, attempt ${followUp.attempt}${limit}` }
  }
  if (followUp) {
    const count = followUp.waits_for.length
    return { state: "waiting", note: count > 0 ? `Waits for ${count} ${count === 1 ? "session" : "sessions"}` : "Starts after this turn" }
  }
  if (state === "reviewing") return { state: "waiting", note: "" }
  const failure = mergeFailure(workspace)
  if (failure) return { state: "failed", note: failure }
  if (landing?.reason === NOTHING_TO_MERGE) return { state: "waiting", note: "Nothing to merge" }
  return { state: "waiting", note: state === "conflict" ? "Conflicts with the target" : "" }
}

/** The factory's reason for a landing without any work. */
const NOTHING_TO_MERGE = "empty"

/** Why the workspace's merge stands still until the user acts, null while nothing failed or the agent is on it. */
export function mergeFailure({ state, last_land: landing, follow_up: followUp, conflict }: ThreadWorkspace): string | null {
  if (followUp || (state !== "open" && state !== "conflict")) return null
  // A conflict without a failed merge comes from bringing the target in, which the backend hands to the agent
  if (!landing || landing.ok || landing.reason === NOTHING_TO_MERGE) return null
  if (state === "conflict") return conflict ? `Conflicts in ${conflict.files.length} ${conflict.files.length === 1 ? "file" : "files"}` : "Conflicts"
  const reason = LANDING_FAILURES[landing.reason ?? ""] ?? landing.reason ?? "The merge failed"
  return reason.charAt(0).toUpperCase() + reason.slice(1)
}

const FULL_RUN_NOTES = { running: "", passed: "Everything passed", failed: "Failed", error: "Could not run" }

/** Empty before the first review or merge. `isAgentWorking` tells a fix under way from one still awaited. */
export function workspaceSteps(workspace: ThreadWorkspace, isAgentWorking: boolean): WorkspaceStep[] {
  const { review_rounds: rounds, state, full_run: fullRun, gate_progress: progress } = workspace
  const isStarted = rounds.length > 0 || state === "landing" || state === "conflict" || workspace.last_land || workspace.follow_up || fullRun
  if (!isStarted) return []
  const last = rounds.at(-1)
  const isMergeStarted = state === "landing" || workspace.last_land?.ok === true
  const isReviewDue = last?.state === "done" && last.verdict === "changes" && !isMergeStarted
  const steps: WorkspaceStep[] = rounds.flatMap((round) => roundSteps(round, round !== last || isMergeStarted, isAgentWorking))
  if (isReviewDue) steps.push({ key: "next-review", kind: "next-review", name: "Review", state: "waiting", note: "", took: null })
  steps.push({ key: "merge", kind: "merge", name: "Merge", took: null, ...mergeState(workspace) })
  if (fullRun) {
    const isRunning = fullRun.state === "running"
    steps.push({
      key: "full-run", kind: "full-run", name: "Full run", took: null,
      state: isRunning ? "merging" : fullRun.state === "passed" ? "done" : "failed",
      note: isRunning && progress ? progressLabel(progress) : FULL_RUN_NOTES[fullRun.state],
    })
  }
  return steps
}
