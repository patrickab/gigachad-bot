// Operation group of `RunHooks.afterStep` (capability `stepHooks`): which sessions have the hook, and the steps their
// Pi processes wait on until a client decides them.
// - A session is hooked when `createSession` gets `hasStepHook`: `sessions.ts` stores `<stateDir>/step-hooks/<id>.json`
//   under the writer lock, for the session's life
// - Such a session is created through a method of this group (`toolLimit` included), so an older, still busy service
//   rejects `outdated` instead of creating it without the hook. One whose MCP servers list `tools` goes through
//   `toolLimit.ts`'s newer method instead
// - A step is the ask Pi's engine extension makes at each `turn_end` anyway (the steer opening, `../piExtension.ts`),
//   which carries the step's tool calls. `TurnControl` offers every opening here; the one of a hooked session that
//   another model request would follow (it made calls, or a message is due) waits here instead of being answered
// - A waiting step lives in the service's memory until some connection decides it, also one that attaches after the
//   one holding the hook was lost. It ends undecided when its turn ends (`interrupt`), its Pi process exits or the
//   session is deleted
// - A client is there as long as it polls `next` (`runHooks.ts` does so while it decides too), and deciding has no
//   time limit then. A step nobody polled for during `STEP_CLIENT_GRACE_MS` interrupts its turn
// - `next` long-polls the session's waiting step; `decide` answers Pi through `TurnControl.answerSteerOpening`, and
//   rejects `not_found` for a step decided already or gone
// Listed in `OPERATION_GROUPS` of `sessionMethods.ts`; builds on `sessions.ts`, `turnControl.ts` and `liveSession.ts`.
import { rmSync } from "node:fs";
import { join } from "node:path";

import { EngineError, type RunStep, type SessionId, type StepDecision } from "harness-bridge";

import { readFileUnlessMissing, writeFileByRename } from "../files";
import { encodeTurnId } from "../ids";
import type { PiRecord } from "../piProcess";
import type { StepCall } from "../piExtension";
import { OPERATIONS, STEP_HOOK_METHODS, type NextAskInput, type StepAsk } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import { LongPollWaiters } from "./longPoll";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import type { TurnControl } from "./turnControl";

/** How long a step waits for a client with the hook: outlasts a client's reconnect and restart. */
export const STEP_CLIENT_GRACE_MS = 5 * 60_000;
const CLIENT_CHECK_INTERVAL_MS = 1_000;

type WaitingStep = {
  requestId: string;
  step: RunStep;
  live: LiveSession;
  piRequestId: string;
  turnKey: string;
  clientCheck: ReturnType<typeof setInterval>;
};

const stepHooks: OperationGroup = {
  ...OPERATIONS.stepHooks,
  register: ({ service, sessions, turnControl }) => {
    const steps = new StepGates(service, sessions, turnControl);
    service.registerMethod(STEP_HOOK_METHODS.createSession, (input) => sessions.createSession(input));
    service.registerMethod(STEP_HOOK_METHODS.isHooked, (input) => steps.isHooked(input.id));
    service.registerMethod(STEP_HOOK_METHODS.nextStep, (input) => steps.next(input));
    service.registerMethod(STEP_HOOK_METHODS.decide, (input) => steps.decide(input));
  },
};

export default stepHooks;

function stepHookFile(stateDir: string, id: SessionId): string {
  return join(stateDir, "step-hooks", `${encodeURIComponent(id)}.json`);
}

export async function writeStepHook(stateDir: string, id: SessionId): Promise<void> {
  await writeFileByRename(stepHookFile(stateDir, id), "{}");
}

async function hasStepHook(stateDir: string, id: SessionId): Promise<boolean> {
  return (await readFileUnlessMissing(stepHookFile(stateDir, id))) !== undefined;
}

class StepGates {
  /** At most one per session: Pi waits for it. */
  private readonly waitingSteps = new Map<SessionId, WaitingStep>();
  private readonly lastPollTimes = new Map<SessionId, number>();
  /** Read once per Pi process, so an unhooked session costs no file access per step. */
  private readonly isLiveSessionHooked = new WeakMap<LiveSession, Promise<boolean>>();
  private readonly pollWaiters = new LongPollWaiters();

  constructor(
    private readonly api: ServiceApi,
    private readonly sessions: Sessions,
    private readonly turnControl: TurnControl,
  ) {
    turnControl.interceptSteerOpenings((live, event) => this.takeOpening(live, event));
    sessions.onLiveSessionStarted((live) => void live.exited.then(() => this.dropStepOf(live)));
    sessions.onTurnEnded((id) => this.cancelStepOfEndedTurn(id));
    api.onStop(() => this.pollWaiters.wakeAll());
    sessions.onSessionDeleted((id) => {
      rmSync(stepHookFile(api.stateDir, id), { force: true });
      this.takeStep(id);
      this.lastPollTimes.delete(id);
      this.pollWaiters.wakeAll();
    });
  }

  async isHooked(id: SessionId): Promise<boolean> {
    await this.sessions.getSession(id);
    return hasStepHook(this.api.stateDir, id);
  }

  async next(input: NextAskInput): Promise<StepAsk | null> {
    await this.sessions.getSession(input.id);
    this.lastPollTimes.set(input.id, Date.now());
    const offered = this.offeredStep(input) ?? (await this.pollWaiters.wait().then(() => this.offeredStep(input)));
    return offered === undefined ? null : { requestId: offered.requestId, step: offered.step };
  }

  async decide({ requestId, decision }: { requestId: string; decision: StepDecision }): Promise<void> {
    const waiting = [...this.waitingSteps.values()].find((step) => step.requestId === requestId);
    if (waiting === undefined) throw new EngineError("not_found", `No step waits on request ${requestId}`);
    const { live, piRequestId, step } = waiting;
    this.takeStep(step.session);
    await live.inEventOrder(() => this.turnControl.answerSteerOpening(live, piRequestId, decision));
  }

  /** Whether the opening is a step to decide, held here instead of being answered at once. */
  private async takeOpening(live: LiveSession, event: PiRecord): Promise<boolean> {
    let isHooked = this.isLiveSessionHooked.get(live);
    if (isHooked === undefined) {
      isHooked = hasStepHook(this.api.stateDir, live.id);
      this.isLiveSessionHooked.set(live, isHooked);
    }
    if (!(await isHooked)) return false;

    const running = this.sessions.runningTurnOf(live.id);
    if (running === undefined || running.isInterruptRequested || live.activeTurnKey !== running.key) return false;
    const calls = JSON.parse(String(event.placeholder)) as StepCall[];
    const isAnotherRequestDue = calls.length > 0 || this.turnControl.isMessageDue(live.id);
    if (!isAnotherRequestDue) return false;

    const piRequestId = String(event.id);
    const step: RunStep = {
      session: live.id,
      turn: encodeTurnId(live.id, running.key),
      calls,
      run: live.conversation.turnUsage(running.key),
    };
    const requestId = JSON.stringify([live.id, piRequestId]);
    const arrivedAt = Date.now();
    const clientCheck = setInterval(() => this.interruptIfUnattended(live.id, arrivedAt), CLIENT_CHECK_INTERVAL_MS);
    this.waitingSteps.set(live.id, { requestId, step, live, piRequestId, turnKey: running.key, clientCheck });
    this.pollWaiters.wakeAll();
    return true;
  }

  private interruptIfUnattended(id: SessionId, arrivedAt: number): void {
    const lastSeenAt = Math.max(arrivedAt, this.lastPollTimes.get(id) ?? 0);
    if (Date.now() - lastSeenAt < STEP_CLIENT_GRACE_MS) return;
    this.takeStep(id);
    this.turnControl.interrupt(id).catch((error: unknown) => console.error(`Pi session ${id}: its unattended step could not be interrupted:`, error));
  }

  /** Removes the session's waiting step, if it has one, and answers it. */
  private takeStep(id: SessionId): WaitingStep | undefined {
    const waiting = this.waitingSteps.get(id);
    if (waiting === undefined) return undefined;
    clearInterval(waiting.clientCheck);
    this.waitingSteps.delete(id);
    return waiting;
  }

  private offeredStep({ id, deciding }: NextAskInput): WaitingStep | undefined {
    const waiting = this.waitingSteps.get(id);
    return waiting === undefined || deciding.includes(waiting.requestId) ? undefined : waiting;
  }

  private cancelStepOfEndedTurn(id: SessionId): void {
    const waiting = this.waitingSteps.get(id);
    if (waiting === undefined || waiting.turnKey === this.sessions.runningTurnOf(id)?.key) return;
    this.takeStep(id);
    waiting.live.send({ type: "extension_ui_response", id: waiting.piRequestId, cancelled: true });
  }

  private dropStepOf(live: LiveSession): void {
    if (this.waitingSteps.get(live.id)?.live === live) this.takeStep(live.id);
  }
}
