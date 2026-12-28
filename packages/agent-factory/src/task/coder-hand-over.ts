/**
 * How a coder or documenter hands over its rounds with `coder_done` and its commit message with `commit_message`, for both
 * hosts of a coder: the turn is opened before its message goes out, a missing hand-over is asked for once, an accepted
 * `coder_done` goes into the task's log once.
 */
import { CODER_DONE, COMMIT_MESSAGE, type AgentContract, type CommitMessage } from "agent-definitions/contracts";
import type { Awaitable } from "harness-bridge";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { canHandOverAgain, checkOf, handOverRefusals, isHandOverAskDue, missingHandOverPrompt, openHandOver, readHandOver, takeHandOver } from "../agents/hand-over.ts";
import { recordRunFact, type HandOverFact } from "../base/run-facts.ts";
import { FactoryError } from "../base/util.ts";
import { handedOverMessage, requireCommitMessage } from "./commitmsg.ts";
import type { OpsDeps } from "./ops.ts";

/** The type of the message that asks a coder for the hand-over its round ended without. */
export const HAND_OVER_ASK_TYPE = "factory-hand-over-ask";

/** What a turn that expects `coder_done` gives its check: the ids of the points and review findings the coder may answer, and whether its round was stopped at the output limit. */
export type CoderDoneGiven = { findings: string[]; isStopped: boolean };

/** Each answered finding is one the task was given, answered once; a stopped round says what is unfinished. */
export const checkCoderDone = checkOf(CODER_DONE, ({ findings = [], unfinished }, { given }) => {
  const { findings: givenIds, isStopped } = given as CoderDoneGiven;
  const validIds = givenIds.length === 0 ? "you were given none: leave findings out" : `the valid ids are ${givenIds.join(", ")}`;
  const answeredIds = findings.map(({ finding }) => finding);
  const faults = answeredIds.flatMap((id, index) => {
    const place = `findings.${index}.finding: ${id}`;
    if (!givenIds.includes(id)) return [`${place} was not given; ${validIds}`];
    return answeredIds.indexOf(id) < index ? [`${place} is named twice; ${validIds}`] : [];
  });
  if (isStopped && unfinished === undefined) faults.push("unfinished: required, as your work was stopped at the output limit");
  if (faults.length > 0) throw new FactoryError("invalid", faults.join("; "));
});

const checkCommitMessage = checkOf(COMMIT_MESSAGE, requireCommitMessage);

/** Takes what the coder hands over without the tool server: its own Pi's call, or its answer outside the conversation. */
export function takeCoderHandOver(session: AgentSession, contract: typeof CODER_DONE | typeof COMMIT_MESSAGE, value: unknown): ReturnType<typeof takeHandOver> {
  const check = contract === CODER_DONE ? checkCoderDone : checkCommitMessage;
  return takeHandOver(session, contract, value, (written, given) => check(written, { values: {}, given }));
}

export type CoderHandOverHost = Pick<OpsDeps, "session" | "appendEntry" | "contextSession" | "taskRecord" | "wave"> & {
  /** The entries of the task's log. */
  logEntries(): Awaitable<readonly object[]>;
  /** Whether the coder has the tool of the contract `name`: a thread of an older release has none and reports in prose. */
  hasTool(name: string): Awaitable<boolean>;
};

/** What the coder's next message asks of it; neither: its round's work. */
export type CoderTurn = { isStopped: boolean; isAskedForCommit: boolean };

export interface CoderHandOver {
  /** Before a message goes to the coder: opens the turn it belongs to, unless that one is open. */
  open(turn: CoderTurn): Promise<void>;
  /** The turn is over without a run fact: the coder's next message opens a new one. */
  closeTurn(): void;
  /** Writes the session's accepted hand-over into the task's log, unless it is there. */
  record(): Promise<void>;
  /** Takes the answer of a coder asked outside its conversation, null when it gave none; why it is refused, else null. */
  takeOutside(message: CommitMessage | null): Promise<string | null>;
  /** The commit message accepted in the opened turn, else null. */
  commitMessage(): Promise<CommitMessage | null>;
  /** At the end of the turn's work: the prompt that asks for a missing hand-over, else null, the turn's run fact written. */
  finish(options: { mayAsk: boolean }): Promise<string | null>;
  /** Whether the coder's last call was refused and it may call again. */
  mayCorrect(): Promise<boolean>;
  /** A step of the coder's run called `tools`. */
  stepEnded(tools: readonly string[]): void;
  /** A message was sent into the coder's running step, which reads it only after that step. */
  steered(): void;
  /** The coder goes on with a message its next step reads. */
  goesOn(): void;
  /** Whether the coder had nothing left to do but to end its run: a run that broke off then has ended. */
  isHandedOver(): Promise<boolean>;
}

type OpenedTurn = {
  round: number;
  kind: "work" | "stopped" | "commit_message";
  /** What it expects; null: nothing. */
  contract: AgentContract<unknown> | null;
  path: HandOverFact["path"];
  isClosed: boolean;
  /** Its run fact is written: a later message of this kind is a new turn's. */
  isFinished: boolean;
  wasMissing: boolean;
};

/** The hand-overs of the task in `host`. */
export function createCoderHandOver(host: CoderHandOverHost): CoderHandOver {
  /** The turn this process opened last. */
  let opened: OpenedTurn | null = null;
  let isLastStepHandOver = false;
  /** A message came during the step at work, whose calls do not answer it. */
  let isSteered = false;

  const outcomeOf = <T>(contract: AgentContract<T>) => readHandOver(host.contextSession(), contract);
  const openedOutcome = () => outcomeOf(opened?.contract ?? CODER_DONE);

  /** Logs what was accepted in `turn`; null: in a turn of a process that died, whose run fact is then written here. */
  async function recordOf(turn: OpenedTurn | null): Promise<void> {
    const round = turn?.round ?? host.session.snapshot?.round;
    if (round === undefined) return;
    const handedOver = await outcomeOf(CODER_DONE);
    if (handedOver.kind !== "accepted") return;
    const { id, value } = handedOver;
    const entries = (await host.logEntries()) as readonly { customType?: string; data?: { id?: string } }[];
    const isLogged = entries.some(({ customType, data }) => customType === "factory-hand-over" && data?.id === id);
    if (isLogged) return;
    // Straight to the log: the snapshot keeps nothing of it.
    host.appendEntry("factory-hand-over", { id, round, value });
    if (turn === null) await recordFact("tool", "accepted", false);
  }

  async function recordFact(path: HandOverFact["path"], outcome: HandOverFact["outcome"], wasMissing: boolean): Promise<void> {
    const session = host.contextSession();
    const task = await host.taskRecord();
    const role = task?.role ?? "coder";
    const agent = { agent: `${role}:${task?.id ?? session.id}`, role, wave: task?.wave ?? null, plan: task?.plan ?? null, session: session.id };
    const refusals = await handOverRefusals(session);
    await recordRunFact({ fact: "hand_over", at: new Date().toISOString(), ...agent, path, expect: "required", outcome, wasMissing, ...refusals });
  }

  return {
    async open({ isStopped, isAskedForCommit }) {
      const { round } = host.session.snapshot!;
      const previous = opened;
      const kind = isStopped ? "stopped" : isAskedForCommit ? "commit_message" : "work";
      const isOver = previous === null || previous.isClosed || previous.isFinished;
      const isOpen = !isOver && previous.round === round && previous.kind === kind;
      if (isOpen) return;
      // Set before the first wait: a message steered in meanwhile belongs to this turn.
      const turn: OpenedTurn = { round, kind, contract: null, path: "tool", isClosed: false, isFinished: false, wasMissing: false };
      opened = turn;
      isLastStepHandOver = isSteered = false;
      await recordOf(previous);
      if (kind === "commit_message") {
        turn.contract = COMMIT_MESSAGE;
        turn.path = (await host.hasTool(COMMIT_MESSAGE.name)) ? "tool" : "text";
        return openHandOver(host.contextSession(), { contract: COMMIT_MESSAGE, expect: "required" });
      }
      if (!(await host.hasTool(CODER_DONE.name))) return openHandOver(host.contextSession(), null);
      turn.contract = CODER_DONE;
      const wave = await host.wave();
      const reviewed = host.session.snapshot!.rejectedFindingIds ?? [];
      const findings = [...(wave?.pointIds ?? []), ...reviewed, ...(wave?.rejectedFindingIds ?? [])];
      const given: CoderDoneGiven = { findings, isStopped };
      await openHandOver(host.contextSession(), { contract: CODER_DONE, expect: "required", given });
    },
    closeTurn() {
      if (opened !== null) opened.isClosed = true;
    },
    record: () => recordOf(opened),
    async takeOutside(message) {
      if (message === null) return null;
      const { isAccepted, text } = await takeCoderHandOver(host.contextSession(), COMMIT_MESSAGE, message);
      if (!isAccepted) return text;
      opened!.path = "text";
      return null;
    },
    async commitMessage() {
      const handedOver = await outcomeOf(COMMIT_MESSAGE);
      return handedOver.kind === "accepted" ? handedOverMessage(handedOver.value) : null;
    },
    async finish({ mayAsk }) {
      const turn = opened;
      if (turn === null || turn.contract === null || turn.isFinished) return null;
      const handedOver = await outcomeOf(turn.contract);
      const isAskDue = mayAsk && isHandOverAskDue(handedOver, "required", turn.wasMissing);
      turn.wasMissing ||= handedOver.kind === "missing";
      if (isAskDue) return missingHandOverPrompt(turn.contract.name);
      turn.isFinished = true;
      await recordFact(turn.path, handedOver.kind, turn.wasMissing);
      return null;
    },
    mayCorrect: async () => (await openedOutcome()).kind === "refused" && canHandOverAgain(host.contextSession()),
    stepEnded(tools) {
      const contract = opened?.contract ?? null;
      isLastStepHandOver = contract !== null && tools.includes(contract.name) && !isSteered;
      isSteered = false;
    },
    steered() {
      isLastStepHandOver = false;
      isSteered = true;
    },
    goesOn() {
      isLastStepHandOver = isSteered = false;
    },
    isHandedOver: async () => isLastStepHandOver && (await openedOutcome()).kind === "accepted",
  };
}
