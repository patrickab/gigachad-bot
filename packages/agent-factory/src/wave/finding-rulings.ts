/**
 * What the rulings of a wave's orchestrator on disputed findings make of the wave's reviews: which findings it still has
 * to rule on, what a review leaves open and whether it counts as an approval. The verdict stays as the reviewer gave it.
 * - A dispute: a rejecting finding whoever fixes rejected and the reviewer kept open, never ruled on before
 * - Pure but for `checkRuleOnFindings`, the check of the orchestrator's hand-over
 */
import { isRejecting, RULE_ON_FINDINGS, type Finding, type FindingRuling, type FindingToSettle } from "agent-definitions/contracts";
import { checkOf } from "../agents/hand-over.ts";
import { FactoryError } from "../base/util.ts";
import { findingIdFaults } from "../task/findings.ts";
import type { JudgedReview, WaveFile, WaveFinalReview, WaveFold } from "./wave-record.ts";

/** A review of a task (`key`) or of the wave, before or after it was recorded. */
type RuledReview = Pick<JudgedReview, "verdict" | "findings" | "answers" | "earlier" | "ruled"> & { key?: string };

/** What a turn on disputed findings gives its check: their ids. */
export type RuleOnFindingsGiven = { findings: string[] };

const isWaivedIn = ({ ruled }: Pick<RuledReview, "ruled">, id: string): boolean =>
  ruled?.rulings.some(({ finding, must_fix }) => finding === id && !must_fix) === true;

/** The findings `review` leaves open: all but those its ruling waived. */
export function standingFindings(review: Pick<RuledReview, "findings" | "ruled">): Finding[] {
  return review.findings.filter(({ id }) => !isWaivedIn(review, id));
}

/** When `review` became an approval: as it was given, or by the ruling that waived all that rejected; null: it is none. */
export function approvedAt(review: RuledReview & { at: string }): string | null {
  if (review.verdict === "approved") return review.at;
  const standing = standingFindings(review);
  const isAnyWaived = standing.length < review.findings.length;
  const isRejectingLeft = standing.some(({ severity }) => isRejecting(severity));
  return isAnyWaived && !isRejectingLeft ? review.ruled!.at : null;
}

/** Whether `review` counts as an approval, the one rule for every step that asks for one. */
export const isApproved = (review: RuledReview & { at: string }): boolean => approvedAt(review) !== null;

/** Every ruling given on the reviews of the same subject as `review`: its task, or the wave. */
function subjectRulings(fold: Pick<WaveFold, "reviews" | "taskReviews">, { key }: Pick<RuledReview, "key">): FindingRuling[] {
  const reviews: readonly JudgedReview[] = key === undefined ? fold.reviews : fold.taskReviews.filter((review) => review.key === key);
  return reviews.flatMap(({ ruled }) => ruled?.rulings ?? []);
}

/** The rulings that hold for what `review` leaves open, one given on an earlier review included. */
export function rulingsOnStanding(fold: Pick<WaveFold, "reviews" | "taskReviews">, review: RuledReview): FindingRuling[] {
  const standingIds = standingFindings(review).map(({ id }) => id);
  return subjectRulings(fold, review).filter(({ finding }) => standingIds.includes(finding));
}

/** The disputed findings of `review` the wave's orchestrator is to rule on; none without one, or once its turn on the review ended. */
export function findingsToRuleOn(fold: Pick<WaveFold, "goal" | "plan" | "reviews" | "taskReviews">, review: RuledReview): Finding[] {
  const hasOrchestrator = fold.goal !== undefined && fold.plan !== null;
  if (!hasOrchestrator || review.ruled !== undefined) return [];
  const { findings, answers = [], earlier = [] } = review;
  const ruledIds = subjectRulings(fold, review).map(({ finding }) => finding);
  return findings.filter(({ id, severity }) => {
    const isAnswerRejected = answers.some(({ finding, answer }) => finding === id && answer === "rejected");
    const isKeptOpen = earlier.some(({ finding, is_settled }) => finding === id && !is_settled);
    return isRejecting(severity) && isAnswerRejected && isKeptOpen && !ruledIds.includes(id);
  });
}

/** The findings rulings on `reviews` waived, as a later review is told of them. */
export function waivedFindings(reviews: readonly JudgedReview[]): FindingToSettle[] {
  return reviews.flatMap(({ findings, answers = [], ruled }) =>
    (ruled?.rulings ?? []).filter(({ must_fix }) => !must_fix).flatMap(({ finding: id, must_fix, reason }) => {
      const finding = findings.find((each) => each.id === id);
      const given = answers.find((each) => each.finding === id);
      return finding === undefined ? [] : [{ finding, answer: given?.answer ?? null, reason: given?.reason ?? null, ruling: { must_fix, reason } }];
    }),
  );
}

/** The wave's last review when it rejected and the wave did not act on it yet: it was recorded for its orchestrator to rule on. */
export function pendingRejection({ fold, events }: Pick<WaveFile, "fold" | "events">): WaveFinalReview | null {
  const last = fold.reviews.at(-1);
  if (fold.stage !== "reviewing" || last?.verdict !== "rejected" || isApproved(last)) return null;
  const isActedOn = events.findLastIndex(({ kind }) => kind === "stage") > events.findLastIndex(({ kind }) => kind === "review");
  return isActedOn ? null : last;
}

/** Refuses rulings that do not name each disputed finding the turn gave exactly once. */
export const checkRuleOnFindings = checkOf(RULE_ON_FINDINGS, ({ rulings }, { given }) => {
  const { findings } = given as RuleOnFindingsGiven;
  const faults = findingIdFaults("rulings", rulings.map(({ finding }) => finding), findings);
  if (faults.length > 0) throw new FactoryError("invalid", faults.join("; "));
});
