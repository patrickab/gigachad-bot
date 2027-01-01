/**
 * How a coder or documenter hands over its rounds, and with them its commit's message, with `coder_done`, for both hosts
 * of a coder: the turn is opened before its message goes out, a missing hand-over is asked for once, an accepted one goes
 * into the task's log and snapshot once.
 */
import { CODER_DONE, type AgentContract, type CoderDone } from "agent-definitions/contracts";
import type { Awaitable } from "harness-bridge";
import type { AgentSession } from "../agents/agent-contexts.ts";
import { namedFindingIds } from "../agents/context-map.ts";
import { canHandOverAgain, checkOf, handOverRefusals, isHandOverAskDue, missingHandOverPrompt, openHandOver, readHandOver, takeHandOver } from "../agents/hand-over.ts";
import { recordRunFact, type HandOverFact } from "../base/run-facts.ts";
import { FactoryError } from "../base/util.ts";
import { changesFaults, commitTitleFaults } from "./commitmsg.ts";
import type { OpsDeps } from "./ops.ts";
import { applyEntry, commitTitle } from "./state.ts";

/** The type of the message that asks a coder for the hand-over its round ended without. */
export const HAND_OVER_ASK_TYPE = "factory-hand-over-ask";

/** What the task's commit has without the coder: its title, null when the coder has to give one, and whether it needs a changelog entry. */
type CommitGiven = { title: string | null; needsChangelog: boolean };

/** What a turn that expects `coder_done` gives its check. */
export type CoderDoneGiven = {
  /** The ids of the points and review findings the coder may answer. */
  findings: string[];
  /** The task's request, whose named findings the coder may answer too; absent in a turn an earlier release opened. */
  request?: string;
  /** Its round was stopped at the output limit. */
  isStopped: boolean;
  /** Absent: nothing is asked for a commit, as the tool of a thread of an earlier release takes no `changes`. */
  commit?: CommitGiven;
};

function commitFaults({ changes, title, changelog = "" }: CoderDone, commit: CommitGiven, isStopped: boolean): string[] {
  if (changes === undefined) return isStopped ? [] : ["changes: required, the bullets of your commit message, or [] when the task changed nothing"];
  // A given title is stored even without a change, so it is checked then too.
  const faults = title === undefined ? [] : commitTitleFaults(title).map((fault) => `title: ${fault}`);
  if (changes.length === 0) return faults;
  faults.push(...changesFaults(changes));
  if (title === undefined && commit.title === null) faults.push("title: required, as this commit has no title yet: the task's own is no commit title or names an earlier commit");
  if (commit.needsChangelog && changelog.trim() === "") faults.push("changelog: required, as this repository keeps a changelog");
  return faults;
}

const REVIEW_FINDING_ID = /^[0-9a-f]{8}$/;

/** Whether `request` names the finding: `finding-7`, also answered as `7`, or a review finding's id as it stands. */
function isNamedInRequest(id: string, request: string): boolean {
  const loggedIds = namedFindingIds(request);
  if (loggedIds.has(id) || loggedIds.has(`finding-${id}`)) return true;
  return REVIEW_FINDING_ID.test(id) && new RegExp(`\\b${id}\\b`).test(request);
}

/** Each answered finding is one the task was given or its request names, answered once; a round that ends the work gives its commit's message, a stopped one says what is unfinished. */
export const checkCoderDone = checkOf(CODER_DONE, (handedOver, { given }) => {
  const { findings = [], unfinished } = handedOver;
  const { findings: givenIds, request = "", isStopped, commit } = given as CoderDoneGiven;
  const validIds = givenIds.length === 0 ? "you were given none: leave findings out" : `the valid ids are ${givenIds.join(", ")}`;
  const answeredIds = findings.map(({ finding }) => finding);
  const faults = answeredIds.flatMap((id, index) => {
    const place = `findings.${index}.finding: ${id}`;
    const isAnswerable = givenIds.includes(id) || isNamedInRequest(id, request);
    if (!isAnswerable) return [`${place} was not given; ${validIds}`];
    return answeredIds.indexOf(id) < index ? [`${place} is named twice; ${validIds}`] : [];
  });
  if (isStopped && unfinished === undefined) faults.push("unfinished: required, as your work was stopped at the output limit");
  if (commit !== undefined) faults.push(...commitFaults(handedOver, commit, isStopped));
  if (faults.length > 0) throw new FactoryError("invalid", faults.join("; "));
});

/** Takes what a coder in its own Pi hands over, which has no tool server. */
export function takeCoderHandOver(session: AgentSession, value: unknown): ReturnType<typeof takeHandOver> {
  return takeHandOver(session, CODER_DONE, value, (written, given) => checkCoderDone(written, { values: {}, given }));
}

export type CoderHandOverHost = Pick<OpsDeps, "session" | "appendEntry" | "contextSession" | "taskRecord" | "wave"> & {
  /** The entries of the task's log. */
  logEntries(): Awaitable<readonly object[]>;
  /** The contract the coder's tool was made of; undefined: a thread of an older release has none and reports in prose. */
  coderTool(): AgentContract<unknown> | undefined;
  /** Whether the task's repository keeps a changelog. */
  keepsChangelog(): Promise<boolean>;
};

export interface CoderHandOver {
  /** Before a message goes to the coder: opens the turn it belongs to, unless that one is open. `isStopped`: at its output limit. */
  open(isStopped: boolean): Promise<void>;
  /** The turn is over without a run fact: the coder's next message opens a new one. */
  closeTurn(): void;
  /** Writes the session's accepted hand-over into the task's log and snapshot, unless it is there. */
  record(): Promise<void>;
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
  isStopped: boolean;
  /** Whether it expects `coder_done`; else nothing. */
  expectsHandOver: boolean;
  isClosed: boolean;
  /** Its run fact is written: a later message is a new turn's. */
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

  const openedOutcome = () => readHandOver(host.contextSession(), CODER_DONE);

  /** Logs what was accepted in `turn`; null: in a turn of a process that died, whose run fact is then written here. */
  async function recordOf(turn: OpenedTurn | null): Promise<void> {
    const round = turn?.round ?? host.session.snapshot?.round;
    if (round === undefined) return;
    const handedOver = await openedOutcome();
    if (handedOver.kind !== "accepted") return;
    const { id, value } = handedOver;
    const entries = (await host.logEntries()) as readonly { customType?: string; data?: { id?: string } }[];
    const isLogged = entries.some(({ customType, data }) => customType === "factory-hand-over" && data?.id === id);
    if (isLogged) return;
    const entry = { id, round, value };
    host.appendEntry("factory-hand-over", entry);
    host.session.snapshot = applyEntry(host.session.snapshot, "factory-hand-over", entry);
    if (turn === null) await recordFact("accepted", false);
  }

  async function recordFact(outcome: HandOverFact["outcome"], wasMissing: boolean): Promise<void> {
    const session = host.contextSession();
    const task = await host.taskRecord();
    const role = task?.role ?? "coder";
    const agent = { agent: `${role}:${task?.id ?? session.id}`, role, wave: task?.wave ?? null, plan: task?.plan ?? null, session: session.id };
    const refusals = await handOverRefusals(session);
    await recordRunFact({ fact: "hand_over", at: new Date().toISOString(), ...agent, path: "tool", expect: "required", outcome, wasMissing, ...refusals });
  }

  /** What the opened turn's check asks for the task's commit. */
  async function commitGiven(isOfWave: boolean): Promise<CommitGiven> {
    return { title: commitTitle(host.session.snapshot!), needsChangelog: !isOfWave && (await host.keepsChangelog()) };
  }

  return {
    async open(isStopped) {
      const { round } = host.session.snapshot!;
      const previous = opened;
      const isOver = previous === null || previous.isClosed || previous.isFinished;
      const isOpen = !isOver && previous.round === round && previous.isStopped === isStopped;
      if (isOpen) return;
      // Set before the first wait: a message steered in meanwhile belongs to this turn.
      const tool = host.coderTool();
      opened = { round, isStopped, expectsHandOver: tool !== undefined, isClosed: false, isFinished: false, wasMissing: false };
      isLastStepHandOver = isSteered = false;
      await recordOf(previous);
      if (tool === undefined) return openHandOver(host.contextSession(), null);
      const wave = await host.wave();
      const reviewed = host.session.snapshot!.rejectedFindingIds ?? [];
      const findings = [...(wave?.pointIds ?? []), ...reviewed, ...(wave?.rejectedFindingIds ?? [])];
      const takesChanges = "changes" in ((tool.schema as { properties?: object }).properties ?? {});
      const { request } = host.session.snapshot!.task;
      const given: CoderDoneGiven = { findings, request, isStopped, ...(takesChanges && { commit: await commitGiven(wave !== null) }) };
      await openHandOver(host.contextSession(), { contract: CODER_DONE, expect: "required", given });
    },
    closeTurn() {
      if (opened !== null) opened.isClosed = true;
    },
    record: () => recordOf(opened),
    async finish({ mayAsk }) {
      const turn = opened;
      if (turn === null || !turn.expectsHandOver || turn.isFinished) return null;
      const handedOver = await openedOutcome();
      const isAskDue = mayAsk && isHandOverAskDue(handedOver, "required", turn.wasMissing);
      turn.wasMissing ||= handedOver.kind === "missing";
      if (isAskDue) return missingHandOverPrompt(CODER_DONE.name);
      turn.isFinished = true;
      await recordFact(handedOver.kind, turn.wasMissing);
      return null;
    },
    mayCorrect: async () => (await openedOutcome()).kind === "refused" && canHandOverAgain(host.contextSession()),
    stepEnded(tools) {
      isLastStepHandOver = opened?.expectsHandOver === true && tools.includes(CODER_DONE.name) && !isSteered;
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
