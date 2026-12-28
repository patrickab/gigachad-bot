// Decides whether and how a turn of a Pi conversation ended, from the messages and records seen of it so far.

/** What is known of a turn so far, as plain JSON data; `Answer` is what the reader keeps of an assistant message. */
export type TurnProgress<Answer> = {
  /** The last assistant message; `null` when there is none or something after it keeps the turn going. */
  answer: Answer | null;
  /** The answer stays the turn's end whatever the running step does, since that step only prunes the context. */
  isPruningAfterAnswer: boolean;
  isHandledWithoutRun: boolean;
  isStoppedAfterStep: boolean;
  isInterrupted: boolean;
};

export type TurnEvent<Answer> =
  | { type: "answered"; answer: Answer }
  | { type: "tool_result" }
  | { type: "steered" }
  | { type: "prune_requested" }
  | { type: "context_injected" }
  | { type: "handled_without_run" }
  | { type: "stopped_after_step" }
  | { type: "interrupted" };

/** `open`: the turn has no end yet. */
export type TurnEnd = "open" | "answered" | "failed" | "interrupted" | "handled_without_run" | "stopped_after_step";

export function newTurnProgress(): TurnProgress<never> {
  return {
    answer: null,
    isPruningAfterAnswer: false,
    isHandledWithoutRun: false,
    isStoppedAfterStep: false,
    isInterrupted: false,
  };
}

export function progressAfter<Answer>(turn: TurnProgress<Answer>, event: TurnEvent<Answer>): TurnProgress<Answer> {
  switch (event.type) {
    case "answered":
      return turn.isPruningAfterAnswer ? turn : { ...turn, answer: event.answer };
    case "tool_result":
      return turn.isPruningAfterAnswer ? turn : { ...turn, answer: null };
    case "steered":
      return { ...turn, answer: null, isPruningAfterAnswer: false };
    case "prune_requested":
      return { ...turn, isPruningAfterAnswer: turn.answer !== null };
    case "context_injected":
      // New work: the answer ends the turn only until the agent reacts, which it does not in a stopped turn.
      return turn.isStoppedAfterStep ? turn : { ...turn, isPruningAfterAnswer: false };
    case "handled_without_run":
      return { ...turn, isHandledWithoutRun: true };
    case "stopped_after_step":
      return { ...turn, isStoppedAfterStep: true };
    case "interrupted":
      return { ...turn, isInterrupted: true };
  }
}

export function turnEndOf(turn: TurnProgress<{ stopReason: string }>): TurnEnd {
  if (turn.isInterrupted) return "interrupted";
  if (turn.isStoppedAfterStep) return "stopped_after_step";
  if (turn.answer === null) return turn.isHandledWithoutRun ? "handled_without_run" : "open";
  switch (turn.answer.stopReason) {
    case "toolUse":
      return "open";
    case "aborted":
      return "interrupted";
    case "error":
      return "failed";
    default:
      return "answered";
  }
}
