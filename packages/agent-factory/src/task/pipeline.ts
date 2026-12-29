/**
 * The pipeline of one round, as control flow over injected steps (`PipelineSteps`). No Pi, no git, no spawn of its own.
 * - A passed round ends in `reviewing` in a wave, else in `merging`, and does not merge: the caller merges once it
 *   knows the run was not aborted
 * - A rebase conflict becomes a `conflict` round, a merge gate failing on the rebased branch a `gates` round
 * - A `map` round asks for missing header comments, once per task; stale notes and overviews never return a task
 * - A hook or gate that exits `INFRA_EXIT` (75, EX_TEMPFAIL) says the environment is broken, not the change: the task
 *   ends `blocked` without feedback to the coder
 * - A fast-lane task (every task outside a wave) runs no gates in its rounds: its merge runs `gates` and `task_gates`
 *   on the rebased branch
 * - A round without a change ends `done`, unless the repository's main checkout changed during the task: the coder's
 *   work may sit there, so the task ends `blocked`, naming the changed paths
 */
import { COMMIT_MESSAGE_PROMPT, commitMessageFallback, isConventionalTitle, type CommitMessage } from "./commitmsg.ts";
import { protectedPaths, type FactoryConfig } from "../base/config.ts";
import { runGates, type GateRecord, type GateTree } from "./gates.ts";
import type { TaskDiff } from "../base/git.ts";
import type { MergeOutcome } from "./merge.ts";
import type { State } from "../answers.ts";
import { commandFeedback, conflictFeedback, conflictMarkersFeedback, CONFLICT_TASKS, customDraft, feedbackDraft, missingHeadersFeedback, missingTestsFeedback, protectedFeedback, reviewFeedback, roundsUsed, stateDraft, COMMIT_ASK_TYPE, type CommitAskDraft, type Draft, type RecordedReview, type Snapshot, type Trigger } from "./state.ts";
import type { GateData } from "../answers.ts";
import { readFindings } from "./findings.ts";
import { errorText, oneLine } from "../base/util.ts";

export interface PipelineSteps {
  status(text: string): void;
  cancelled(): boolean;
  /** True when a user message is queued: it starts a coder turn as soon as the round's pipeline returns. */
  pendingMessages(): boolean;
  config(): FactoryConfig;
  /** The task's checkout the round's gates run in, `base` the commit the task branched from (as its diff is taken). */
  checkout: Pick<GateTree, "root" | "exec" | "cleanup" | "base">;
  /** Whose the round's gate runs are (contract run-facts): the task's wave, plan and key (a task outside a wave: its id). */
  scope(): Promise<Omit<GateRecord, "kind">>;
  diff(): Promise<TaskDiff>;
  /** The paths of the repository's main checkout whose `git status` entry was not there at the task's start. */
  mainCheckoutChanges(): Promise<string[]>;
  merge(config: FactoryConfig): Promise<MergeOutcome>;
  /** The conflicting files of a rebase in progress in the folder of the task's run, null when none is. */
  openRebase(): Promise<string[] | null>;
  /** True when a passed round asks the coder for the commit message before it ends; `inWave`: the task belongs to a wave. */
  askCommitMessage(inWave: boolean): boolean;
  /**
   * True when the task belongs to a wave: a passed round rests `reviewing` for the wave's reviewer instead of
   * merging.
   */
  inWave(): Promise<boolean>;
  /** The test files the task's wave names for it now; none outside a wave. */
  testFiles(): Promise<string[]>;
  /**
   * Carries the notes of moved files among the changed `paths`, then answers which of them are code files without a header
   * comment in the task worktree as it is now; none once the task had its `map` round.
   */
  headerlessFiles(paths: string[]): Promise<string[]>;
}

export interface RoundResult {
  entries: Draft[];
  /** True when the entries end with feedback and the coder runs the next round. */
  continue: boolean;
  /** Set when the entries end with the commit message ask: the state the round passed into, once answered. */
  commitAsk?: State;
}

export function commitAskDraft(round: number): CommitAskDraft {
  return { type: "custom_message", customType: COMMIT_ASK_TYPE, content: COMMIT_MESSAGE_PROMPT, display: true, details: { round } };
}

/**
 * The entries after the coder was asked for the commit message of a round that passed into `passedInto`: the message
 * `given` (null: none was accepted, the task title is it; a conventional task title stays its title) and that state, or a message round when a user message is queued.
 */
export function commitAnswerDrafts(snapshot: Snapshot, given: CommitMessage | null, passedInto: State, pendingMessages: boolean): RoundResult {
  const { title } = snapshot.task;
  const answered = given ?? commitMessageFallback(title);
  // A follow-up run on a merged task is a commit of its own: the task title named the first one.
  const keepsTitle = isConventionalTitle(title) && snapshot.mergedCommit === null;
  const message = keepsTitle ? { ...answered, title } : answered;
  const entries: Draft[] = [customDraft("factory-commit-message", message), stateDraft(passedInto, snapshot.round, "passed")];
  return pendingMessages ? { entries: [...entries, ...messageRoundDrafts(snapshot.round)], continue: true } : { entries, continue: false };
}

function lastLine(output: string): string {
  const lines = output.trim().split("\n");
  return (lines[lines.length - 1] ?? "").slice(0, 200);
}

/**
 * The round a queued message gets after round `round` ended. That message starts a coder turn right after the
 * boundary, with no `before_agent_start`.
 */
export function messageRoundDrafts(round: number): Draft[] {
  return [customDraft("factory-round", { round: round + 1, trigger: "message" }), stateDraft("running", round + 1, "message")];
}

/**
 * A problem found in the snapshot's round: the next coder round, its feedback and `running` (a round in progress is
 * `running` already), or the feedback and `blocked`: `max_rounds: <trigger>` when the run used up its `maxRounds`,
 * or `conflict: ...` after `CONFLICT_TASKS` conflict rounds in a row. Conflict and map rounds are not charged against
 * `maxRounds`; a map round needs no limit of its own, as `runRound` opens one per task.
 */
function nextRound(snapshot: Snapshot, trigger: Trigger, text: string): RoundResult {
  const { round } = snapshot;
  const feedback = feedbackDraft(round, trigger, text);
  const block = (reason: string): RoundResult => ({ entries: [feedback, stateDraft("blocked", round, reason)], continue: false });
  // DECISION GATE: Whether a task gets another round: factory, from rounds used against the task's `maxRounds`
  if (trigger === "conflict") {
    if (snapshot.conflictRounds >= CONFLICT_TASKS) return block(`conflict: its ${CONFLICT_TASKS} conflict rounds are used up`);
  } else if (trigger !== "map" && roundsUsed(snapshot) >= snapshot.task.settings.maxRounds) return block(`max_rounds: ${trigger}`);
  const running = snapshot.state === "running" ? [] : [stateDraft("running", round + 1, trigger)];
  return { entries: [customDraft("factory-round", { round: round + 1, trigger }), feedback, ...running], continue: true };
}

/** The entries after `merging`: the merge gates, the merge and the state it ends in. */
export async function runMerge(snapshot: Snapshot, config: FactoryConfig, steps: PipelineSteps): Promise<Draft[]> {
  const { round } = snapshot;
  steps.status(`round ${round}: merge`);
  const { gates, result } = await steps.merge(config);
  const drafts: Draft[] = gates.map((gate) => customDraft("factory-gate", gate));
  // Nothing was merged: the coder resolves the conflict or the failed gate in a round of its own, unless cancelled.
  const problem = (trigger: Trigger, text: string): Draft[] => [...drafts, ...nextRound(snapshot, trigger, text).entries];
  switch (result.kind) {
    case "conflict":
      if (steps.cancelled()) return [...drafts, stateDraft("cancelled", round, "cancelled")];
      return problem("conflict", conflictFeedback(round, snapshot.task.mainBranch, result.files, false, result.stack));
    case "gate_failed": {
      const { verdict, failing } = result.run;
      if (steps.cancelled()) return [...drafts, stateDraft("cancelled", round, "cancelled")];
      if (verdict === "infra") return [...drafts, stateDraft("blocked", round, `infra: ${lastLine(failing.output)}`)];
      return problem("gates", `After the rebase onto ${snapshot.task.mainBranch}: ${commandFeedback(round, failing.argv, failing)}`);
    }
    case "conflict_markers":
      if (steps.cancelled()) return [...drafts, stateDraft("cancelled", round, "cancelled")];
      return problem("conflict", conflictMarkersFeedback(round, result.files));
    case "dirty":
      return [...drafts, stateDraft("blocked", round, "dirty")];
    case "merged": {
      const { merge } = result;
      drafts.push(customDraft("factory-merge", merge));
      // A failed `after_merge` hook cannot undo the merge: the task is done, and says what is left to do.
      return [...drafts, stateDraft("done", round, merge.error ? "merged, after_merge failed" : "merged")];
    }
    case "failed":
      drafts.push(customDraft("factory-merge", result.merge));
      drafts.push(steps.cancelled() ? stateDraft("cancelled", round, "cancelled") : stateDraft("blocked", round, "merge_failed"));
      return drafts;
  }
}

/** Everything after a coder turn: hooks, gates, protected paths, named test files, missing headers, then `reviewing` in a wave, else `merging`. */
export async function runRound(snapshot: Snapshot, steps: PipelineSteps): Promise<RoundResult> {
  const { round, task } = snapshot;
  const drafts: Draft[] = [];
  const messageRound = (): RoundResult => {
    drafts.push(...messageRoundDrafts(round));
    return { entries: drafts, continue: true };
  };
  const end = (state: State, reason: string): RoundResult => {
    drafts.push(stateDraft(state, round, reason));
    return state !== "cancelled" && steps.pendingMessages() ? messageRound() : { entries: drafts, continue: false };
  };
  const problem = (trigger: Trigger, text: string): RoundResult => {
    const next = nextRound(snapshot, trigger, text);
    drafts.push(...next.entries);
    return next.continue || !steps.pendingMessages() ? { entries: drafts, continue: next.continue } : messageRound();
  };

  try {
    const config = steps.config();
    const conflicts = await steps.openRebase();
    if (conflicts) return problem("conflict", conflictFeedback(round, task.mainBranch, conflicts, true));
    const roundGates = task.settings.lane === "fast" ? [] : config.gates;
    if (roundGates.length > 0) steps.status(`round ${round}: gates`);
    // The round's gates are all of `config.gates`: every step books its cores as a check.
    const { wave, plan, task: taskKey } = await steps.scope();
    const recordAs: GateRecord = { kind: "task", wave, plan, task: taskKey };
    const gateRun = await runGates(roundGates, { ...steps.checkout, recordAs, gatesQueue: roundGates, stop: steps.cancelled });
    const gates: GateData[] = gateRun.steps.map((step) => ({ ...step, round, phase: "gates" }));
    drafts.push(...gates.map((gate) => customDraft("factory-gate", gate)));
    if (gates.length > 0 && steps.cancelled()) return end("cancelled", "cancelled");
    const { failing } = gateRun;
    if (failing !== null && gateRun.verdict === "infra") return end("blocked", `infra: ${lastLine(failing.output)}`);
    if (failing !== null) return problem("gates", commandFeedback(round, failing.argv, failing));

    steps.status(`round ${round}: diff`);
    const diff = await steps.diff();
    // Nothing differs from the diff base, whatever opened the round: nothing to review, approve or merge. A conflict
    // task still merges: its commit tells git that the conflicting commit is in.
    if (diff.paths.length === 0 && task.mergesIn === undefined) {
      const mainCheckoutChanges = await steps.mainCheckoutChanges();
      if (mainCheckoutChanges.length === 0) return end("done", "no_changes");
      return end("blocked", `main_checkout_changed: the worktree has no change, but the main checkout changed during the task: ${mainCheckoutChanges.join(", ")}`);
    }
    const touched = protectedPaths(diff.paths, config.protected);
    if (touched.length > 0) return problem("protected", protectedFeedback(round, touched));
    // A follow-up run on a merged task diffs against the merged base: its tests are in the first commit.
    if (snapshot.mergedCommit === null) {
      const missing = (await steps.testFiles()).filter((file) => !diff.paths.includes(file));
      if (missing.length > 0) return problem("tests", missingTestsFeedback(round, missing));
      steps.status(`round ${round}: map`);
      // A map that cannot be read names no file: it never fails a task.
      const headerless = await steps.headerlessFiles(diff.paths).catch((error: unknown) => {
        console.error(`factory: the map could not be read, no file is asked for a header: ${errorText(error)}`);
        return [];
      });
      // Asked once per task: a file that cannot take a header must not burn its rounds.
      if (!snapshot.mapReturned && headerless.length > 0) return problem("map", missingHeadersFeedback(round, headerless));
    }

    const byWave = await steps.inWave();
    // The message is about a change that is neither approved nor merged yet: it goes first.
    if (steps.pendingMessages()) return messageRound();
    const passedInto: State = byWave ? "reviewing" : "merging";
    if (steps.askCommitMessage(byWave)) {
      drafts.push(commitAskDraft(round));
      return { entries: drafts, continue: true, commitAsk: passedInto };
    }
    return end(passedInto, "passed");
  } catch (error) {
    return steps.cancelled() ? end("cancelled", "cancelled") : end("blocked", `pipeline_error: ${errorText(error)}`);
  }
}

/**
 * The entries of the wave reviewer's verdict on a task resting `reviewing` in the snapshot's round (`/factory
 * reviewed`): the `factory-review` entry, then `merging` when it approves; with a rejecting finding the next
 * round and its feedback (only those findings), or `blocked`, `max_rounds: review`, when the run's rounds are used up;
 * `blocked`, `review_<status>` and why the run failed, when the reviewer gave no verdict. `review` null: a task without a review of its own,
 * its turn to merge.
 */
export function reviewedDrafts(snapshot: Snapshot, review: RecordedReview | null): RoundResult {
  const { round } = snapshot;
  if (review === null) return { entries: [stateDraft("merging", round, "passed")], continue: false };
  const findings = readFindings(review.round, review.findings);
  const entries: Draft[] = [customDraft("factory-review", { ...review, findings })];
  if (review.status !== "ok") {
    const why = review.error === undefined ? "" : `: ${oneLine(review.error)}`;
    return { entries: [...entries, stateDraft("blocked", round, `review_${review.status}${why}`)], continue: false };
  }
  if (review.approved) return { entries: [...entries, stateDraft("merging", round, "approved")], continue: false };
  const next = nextRound(snapshot, "review", reviewFeedback(round, findings, review.earlier, review.rulings));
  return { entries: [...entries, ...next.entries], continue: next.continue };
}
