/**
 * The `reviews.findings` and `reviews.texts` answers (contract review-records): what reviews of waves and workspaces
 * found and what became of it, and what their reviewers were given, for programs that keep them. Read from the waves'
 * and workspaces' logs, the plans' points and the reviewers' session folders; null is what those do not hold.
 */
import { isRejecting, type Finding } from "agent-definitions/contracts";
import { readFile, stat } from "node:fs/promises";
import { ANSWER_VERSIONS, type ReviewFindingRow, type ReviewFindingsExport, type ReviewTextRow, type ReviewTextsExport } from "../answers.ts";
import { readAgentContexts, type AgentContext } from "../agents/agent-contexts.ts";
import { ownFactoryRoot, releaseOfPath } from "../base/release-roots.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { ifMissing } from "../base/util.ts";
import { findingPointId, pointOutcomes, type PointOutcome } from "../plan/plan-points.ts";
import { newFindings } from "../task/findings.ts";
import { reviewDiffFile } from "../task/reviewer.ts";
import type { WaveFinalReview, WaveFold, WaveTaskReview } from "../wave/wave-record.ts";
import { listWaves, waveReviewsDir } from "../wave/wave-store.ts";
import { reviewSessionDir, workspaceReviewDiffFile } from "../workspace/workspace-review-log.ts";
import { periodStartMs, waveReviewId, wavesEndedSince, workspaceReviewsSince, type WorkspaceReview } from "./figures-export.ts";

type RecordedWaveReview = WaveTaskReview | WaveFinalReview;

/** `from`: ISO; the findings of the reviews `figures.export` answers for it, by default all. */
export async function reviewFindingsExport({ from }: { from?: string } = {}): Promise<ReviewFindingsExport> {
  const fromMs = periodStartMs("reviews.findings", from);
  const at = new Date().toISOString();
  const [files, workspaceReviews] = await Promise.all([listWaves({ scope: "all" }), workspaceReviewsSince(fromMs)]);
  const folds = wavesEndedSince(files, fromMs).map(({ fold }) => fold);
  const points = await pointsOfPlans(folds);
  return {
    version: ANSWER_VERSIONS["reviews.findings"],
    release: releaseOfPath(ownFactoryRoot),
    at,
    findings: [...folds.flatMap((fold) => waveFindingRows(fold, points)), ...workspaceReviews.flatMap(workspaceFindingRows)],
  };
}

/** The points of every plan the waves belong to, by their id, which no two plans share. */
async function pointsOfPlans(folds: readonly WaveFold[]): Promise<Map<string, PointOutcome>> {
  const plans = new Set(folds.flatMap(({ plan }) => (plan === null ? [] : [plan])));
  const pointsPerPlan = await Promise.all([...plans].map(pointOutcomes));
  return new Map(pointsPerPlan.flatMap((points) => [...points]));
}

function waveFindingRows(fold: WaveFold, points: ReadonlyMap<string, PointOutcome>): ReviewFindingRow[] {
  const reviewsPerTask = Map.groupBy(fold.taskReviews, ({ taskId }) => taskId).values();
  return [...reviewsPerTask, fold.reviews].flatMap((reviews) => subjectFindingRows(fold.id, reviews, points));
}

/** The findings of `reviews`, all those of one task or of the wave itself, oldest first; each once, for the review that raised it. */
function subjectFindingRows(wave: string, reviews: readonly RecordedWaveReview[], points: ReadonlyMap<string, PointOutcome>): ReviewFindingRow[] {
  const raisedIds = new Set<string>();
  return reviews.filter(hasReviewerRun).flatMap((review) => {
    const raised = newFindings(review).filter(({ id }) => !raisedIds.has(id));
    for (const { id } of raised) raisedIds.add(id);
    const task = "key" in review ? review.key : null;
    return raised.map((finding) => ({
      ...findingRow(waveReviewId(wave, review), review.at, finding),
      ...whatBecameOf(finding.id, reviews),
      point: isRejecting(finding.severity) ? null : (points.get(findingPointId(wave, task, finding)) ?? null),
    }));
  });
}

/** What the `reviews` of its task or wave say of the finding `id`. */
function whatBecameOf(id: string, reviews: readonly RecordedWaveReview[]): Pick<ReviewFindingRow, "answers" | "settlements" | "ruling"> {
  const ofFinding = ({ finding }: { finding: string }): boolean => finding === id;
  const ruling = reviews.flatMap(({ ruled }) => ruled?.rulings ?? []).findLast(ofFinding);
  return {
    answers: reviews.flatMap(({ round, answers = [] }) => answers.filter(ofFinding).map(({ answer, reason }) => ({ round, answer, reason }))),
    settlements: reviews.flatMap(({ round, earlier = [] }) => earlier.filter(ofFinding).map(({ is_settled, reason }) => ({ round, isSettled: is_settled, reason }))),
    ruling: ruling === undefined ? null : { mustFix: ruling.must_fix, reason: ruling.reason },
  };
}

function workspaceFindingRows(review: WorkspaceReview): ReviewFindingRow[] {
  return newFindings(review).map((finding) => ({ ...findingRow(review.session, review.at, finding), answers: [], settlements: [], ruling: null, point: null }));
}

function findingRow(review: string, at: string, finding: Finding): Omit<ReviewFindingRow, "answers" | "settlements" | "ruling" | "point"> {
  const { id, file, line, severity, claim, failing_scenario, fix } = finding;
  return { review, finding: id, at, file, line, severity, claim, failingScenario: failing_scenario, fix };
}

/** `ids`: of reviews as `figures.export` gives them; an unknown one and one of a review marked `unchanged` have no row. */
export async function reviewTextsExport({ ids }: { ids: string[] }): Promise<ReviewTextsExport> {
  const at = new Date().toISOString();
  const wantedIds = new Set(ids);
  const [files, workspaceReviews] = await Promise.all([listWaves({ scope: "all" }), workspaceReviewsSince(-Infinity)]);
  const waveTexts = await Promise.all(wavesEndedSince(files, -Infinity).map(({ fold }) => waveTextRows(fold, wantedIds)));
  const workspaceTexts = await Promise.all(workspaceReviews.filter(({ session }) => wantedIds.has(session)).map(workspaceTextRow));
  return {
    version: ANSWER_VERSIONS["reviews.texts"],
    release: releaseOfPath(ownFactoryRoot),
    at,
    texts: [...waveTexts.flat(), ...workspaceTexts],
  };
}

async function waveTextRows(fold: WaveFold, wantedIds: ReadonlySet<string>): Promise<ReviewTextRow[]> {
  const reviews: RecordedWaveReview[] = [...fold.taskReviews, ...fold.reviews];
  const wanted = reviews.filter((review) => review.scope !== "unchanged" && wantedIds.has(waveReviewId(fold.id, review)));
  if (wanted.length === 0) return [];
  const { launches } = await readRunFacts({ wave: fold.id });
  return Promise.all(
    wanted.map(async (review) => {
      const { sessionId } = review;
      const contexts = sessionId === null ? [] : await readAgentContexts({ dir: waveReviewsDir(fold.id), id: sessionId });
      const sessionLaunches = launches.filter(({ session }) => session === sessionId);
      return {
        id: waveReviewId(fold.id, review),
        launchRelease: ownLaunch(review, reviews, sessionLaunches)?.release ?? null,
        tree: review.tree ?? null,
        base: "base" in review ? review.base : null,
        parts: promptParts(ownLaunch(review, reviews, contexts)),
        ...(await ownWaveDiff(fold.id, review)),
        report: review.report ?? null,
      };
    }),
  );
}

async function workspaceTextRow({ workspace, session, release, tree, base }: WorkspaceReview): Promise<ReviewTextRow> {
  // The session is the review's own: a rate-limit rerun is its only other launch.
  const contexts = await readAgentContexts({ dir: reviewSessionDir(workspace), id: session });
  const diff = await servedDiff(workspaceReviewDiffFile(workspace, session));
  return { id: session, launchRelease: release, tree, base, parts: promptParts(contexts.at(-1)), ...diff, report: null };
}

/** Whether a reviewer ran for the review; one of a release before the scopes shows it by its time alone. */
function hasReviewerRun({ scope, wallMs }: RecordedWaveReview): boolean {
  return scope !== "unchanged" && wallMs > 0;
}

/**
 * The launch behind `review` among those of its session, which serves several of the wave's `reviews`: the last one before
 * its run began and after the session's review before it ended. A launch cut short or stopped by a rate limit precedes it.
 */
function ownLaunch<Launch extends { at: string }>(review: RecordedWaveReview, reviews: readonly RecordedWaveReview[], sessionLaunches: readonly Launch[]): Launch | undefined {
  if (!hasReviewerRun(review)) return undefined;
  const endMs = Date.parse(review.at);
  const startMs = endMs - review.wallMs;
  const earlierEndsMs = reviews
    .filter((other) => other.sessionId === review.sessionId && hasReviewerRun(other))
    .map(({ at }) => Date.parse(at))
    .filter((otherEndMs) => otherEndMs < endMs);
  const previousEndMs = Math.max(-Infinity, ...earlierEndsMs);
  return sessionLaunches.findLast(({ at }) => {
    const launchMs = Date.parse(at);
    return previousEndMs < launchMs && launchMs <= startMs;
  });
}

function promptParts(context: AgentContext | undefined): ReviewTextRow["parts"] {
  return context?.parts.map(({ name, stable, text }) => ({ name, isStable: stable, text })) ?? null;
}

type ServedDiff = Pick<ReviewTextRow, "paths" | "patch">;
const NO_DIFF: ServedDiff = { paths: null, patch: null };

/** The diff `review` was given. A file written after it ended is that of a later run of the same round. */
async function ownWaveDiff(wave: string, review: RecordedWaveReview): Promise<ServedDiff> {
  if (!hasReviewerRun(review)) return NO_DIFF;
  const diffName = "key" in review ? `${review.key}-round-${review.round}` : `wave-round-${review.round}`;
  const file = reviewDiffFile(waveReviewsDir(wave), diffName);
  const written = await ifMissing(stat(file), null);
  const isOwn = written !== null && written.mtimeMs <= Date.parse(review.at);
  return isOwn ? servedDiff(file) : NO_DIFF;
}

async function servedDiff(file: string): Promise<ServedDiff> {
  const text = await ifMissing(readFile(file, "utf8"), null);
  if (text === null) return NO_DIFF;
  const { paths, patch } = JSON.parse(text) as { paths: string[]; patch: string };
  return { paths, patch };
}
