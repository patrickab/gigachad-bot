// Operation group of `afterStep` hooks: which sessions have one, and the steps that wait until a client decides them. A
// step no client asks for during `STEP_CLIENT_GRACE_MS` interrupts its turn.
import { rmSync } from "node:fs";
import { join } from "node:path";

import type { RunStep, SessionId, StepDecision } from "harness-bridge";

import { readFileUnlessMissing, writeFileByRename } from "../../files";
import { encodeTurnId } from "../ids";
import type { PiRecord } from "../piProcess";
import type { StepCall } from "../piExtension";
import { OPERATIONS, STEP_HOOK_METHODS, type NextAskInput, type StepAsk } from "../wire/operations";
import type { LiveSession } from "./liveSession";
import type { ServiceApi } from "./server";
import type { OperationGroup } from "./sessionMethods";
import type { Sessions } from "./sessions";
import type { TurnControl } from "./turnControl";
import { WaitingAsks } from "./waitingAsks";

/** Outlasts a client's reconnect and restart. */
export const STEP_CLIENT_GRACE_MS = 5 * 60_000;
const CLIENT_CHECK_INTERVAL_MS = 1_000;

const stepHooks: OperationGroup = {
  ...OPERATIONS.stepHooks,
  register: ({ service, sessions, turnControl }) => {
    const steps = new StepGates(service, sessions, turnControl);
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
  private readonly waitingSteps: WaitingAsks<{ step: RunStep }>;
  private readonly lastPollTimes = new Map<SessionId, number>();
  /** Read once per Pi process, so an unhooked session costs no file access per step. */
  private readonly isLiveSessionHooked = new WeakMap<LiveSession, Promise<boolean>>();

  constructor(
    private readonly api: ServiceApi,
    private readonly sessions: Sessions,
    private readonly turnControl: TurnControl,
  ) {
    this.waitingSteps = new WaitingAsks(api, sessions, "step");
    turnControl.interceptSteerOpenings((live, event) => this.takeOpening(live, event));
    sessions.onSessionDeleted((id) => {
      rmSync(stepHookFile(api.stateDir, id), { force: true });
      this.lastPollTimes.delete(id);
    });
  }

  async isHooked(id: SessionId): Promise<boolean> {
    await this.sessions.getSession(id);
    return hasStepHook(this.api.stateDir, id);
  }

  async next(input: NextAskInput): Promise<StepAsk | null> {
    await this.sessions.getSession(input.id);
    this.lastPollTimes.set(input.id, Date.now());
    return this.waitingSteps.next(input);
  }

  async decide({ requestId, decision }: { requestId: string; decision: StepDecision }): Promise<void> {
    const { live, piRequestId } = this.waitingSteps.take(requestId);
    await live.inEventOrder(() => this.turnControl.answerSteerOpening(live, piRequestId, decision));
  }

  /** Whether the opening is held here as a step to decide, instead of being answered at once. */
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

    const step: RunStep = {
      session: live.id,
      turn: encodeTurnId(live.id, running.key),
      calls,
      run: live.conversation.turnUsage(running.key),
    };
    const arrivedAt = Date.now();
    const clientCheck = setInterval(() => this.interruptIfUnattended(live.id, arrivedAt), CLIENT_CHECK_INTERVAL_MS);
    this.waitingSteps.add({
      live,
      piRequestId: String(event.id),
      turnKey: running.key,
      content: { step },
      onEnded: () => clearInterval(clientCheck),
    });
    return true;
  }

  private interruptIfUnattended(id: SessionId, arrivedAt: number): void {
    const lastSeenAt = Math.max(arrivedAt, this.lastPollTimes.get(id) ?? 0);
    if (Date.now() - lastSeenAt < STEP_CLIENT_GRACE_MS) return;
    this.waitingSteps.dropOfSession(id);
    this.turnControl.interrupt(id).catch((error: unknown) => console.error(`Pi session ${id}: its unattended step could not be interrupted:`, error));
  }
}
