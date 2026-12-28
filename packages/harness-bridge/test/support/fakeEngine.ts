// An in-memory fake of the `Engine` for tests of code built on an engine: a test scripts how each turn ends and reads
// what was sent. Turns end at once, and what such code does not need rejects `unsupported`.
import {
  EngineError,
  type Capability,
  type Engine,
  type Harness,
  type HandoffResult,
  type HarnessId,
  type SessionId,
  type SessionSummary,
  type TurnId,
  type TurnResult,
} from "../../src/contract";

type CreateSessionInput = Parameters<Engine["createSession"]>[0];
type SendInput = Parameters<Engine["send"]>[1];

export type FakeTurn = {
  result: TurnResult;
  awaitError?: EngineError;
};

const COMPLETED_TURN: FakeTurn = { result: { status: "completed", usage: null } };

export function fakeHarness(id: string, capabilities: Capability[] = []): Harness {
  return { id: id as HarnessId, label: id, capabilities: new Set(capabilities), models: [] };
}

export class FakeEngine implements Engine {
  readonly capabilities: ReadonlySet<Capability>;
  readonly createSessionCalls: CreateSessionInput[] = [];
  readonly sendCalls: { session: SessionId; input: SendInput }[] = [];
  readonly handoffCalls: { session: SessionId; input: Parameters<Engine["handoff"]>[1] }[] = [];
  handoffResult: HandoffResult | undefined;

  private readonly scriptedTurns: FakeTurn[] = [];
  private readonly turns = new Map<TurnId, FakeTurn>();
  private readonly sessionIds = new Set<SessionId>();

  constructor(private readonly harnessList: Harness[]) {
    this.capabilities = new Set(harnessList.flatMap((harness) => [...harness.capabilities]));
  }

  /** Queues how the next `send` plays out; a `send` with nothing queued completes without output. */
  scriptTurn(turn: FakeTurn): void {
    this.scriptedTurns.push(turn);
  }

  async harnesses(): Promise<Harness[]> {
    return this.harnessList;
  }

  async createSession(input: CreateSessionInput): Promise<SessionSummary> {
    this.createSessionCalls.push(input);
    const id = `session-${this.createSessionCalls.length}` as SessionId;
    this.sessionIds.add(id);
    const now = new Date().toISOString();
    return {
      id,
      harness: input.harness,
      model: input.model,
      thinking: input.thinking ?? null,
      workspace: input.workspace,
      isReadOnly: false,
      title: input.title ?? "",
      createdAt: now,
      updatedAt: now,
      status: "idle",
      archived: false,
      pinned: false,
      visibility: input.visibility ?? "listed",
    };
  }

  async send(session: SessionId, input: SendInput): Promise<TurnId> {
    if (!this.sessionIds.has(session)) throw new EngineError("not_found", `Unknown session ${session}`);
    this.sendCalls.push({ session, input });
    const turnId = `turn-${this.sendCalls.length}` as TurnId;
    const turn = this.scriptedTurns.shift() ?? COMPLETED_TURN;
    this.turns.set(turnId, turn);
    return turnId;
  }

  async awaitTurn(turnId: TurnId): Promise<TurnResult> {
    const turn = this.turns.get(turnId);
    if (turn === undefined) throw new EngineError("not_found", `Unknown turn ${turnId}`);
    if (turn.awaitError !== undefined) throw turn.awaitError;
    return turn.result;
  }

  async handoff(session: SessionId, input: Parameters<Engine["handoff"]>[1]): Promise<HandoffResult> {
    this.handoffCalls.push({ session, input });
    if (this.handoffResult === undefined) throw new EngineError("unsupported", "No handoff is scripted", "handoff");
    return this.handoffResult;
  }

  modelRequests = unsupported<Engine["modelRequests"]>("modelRequests");
  resourceUsage = unsupported<Engine["resourceUsage"]>("resourceUsage");
  sessionUsage = unsupported<Engine["sessionUsage"]>("sessionUsage");
  getSession = unsupported<Engine["getSession"]>("getSession");
  transcript = unsupported<Engine["transcript"]>("transcript");
  list = unsupported<Engine["list"]>("list");
  search = unsupported<Engine["search"]>("search");
  archive = unsupported<Engine["archive"]>("archive");
  setVisibility = unsupported<Engine["setVisibility"]>("setVisibility");
  pin = unsupported<Engine["pin"]>("pin");
  rename = unsupported<Engine["rename"]>("rename");
  interrupt = unsupported<Engine["interrupt"]>("interrupt");
  image = unsupported<Engine["image"]>("image");
  contextUsage = unsupported<Engine["contextUsage"]>("contextUsage");
  checkpoints = unsupported<Engine["checkpoints"]>("checkpoints");
  rewind = unsupported<Engine["rewind"]>("rewind");
  fork = unsupported<Engine["fork"]>("fork");
  setModel = unsupported<Engine["setModel"]>("setModel");
  commands = unsupported<Engine["commands"]>("commands");
  runCommand = unsupported<Engine["runCommand"]>("runCommand");
  pendingDialogs = unsupported<Engine["pendingDialogs"]>("pendingDialogs");
  answerDialog = unsupported<Engine["answerDialog"]>("answerDialog");
  deleteSession = unsupported<Engine["deleteSession"]>("deleteSession");
  requireDeletable = unsupported<Engine["requireDeletable"]>("requireDeletable");
  attachHooks = unsupported<Engine["attachHooks"]>("attachHooks");
  pendingMessages = unsupported<Engine["pendingMessages"]>("pendingMessages");
  takeBackPending = unsupported<Engine["takeBackPending"]>("takeBackPending");
  steerPending = unsupported<Engine["steerPending"]>("steerPending");
  removeTurn = unsupported<Engine["removeTurn"]>("removeTurn");
  contextBreakdown = unsupported<Engine["contextBreakdown"]>("contextBreakdown");
  setAgent = unsupported<Engine["setAgent"]>("setAgent");
  moveSession = unsupported<Engine["moveSession"]>("moveSession");
  sendOnce = unsupported<Engine["sendOnce"]>("sendOnce");
  sentTurn = unsupported<Engine["sentTurn"]>("sentTurn");
  btw = unsupported<Engine["btw"]>("btw");
  injectContext = unsupported<Engine["injectContext"]>("injectContext");

  events(): AsyncIterable<never> {
    throw new EngineError("unsupported", "The fake engine streams no events");
  }

  async close(): Promise<void> {}
}

function unsupported<Operation extends (...args: never[]) => Promise<unknown>>(name: string): Operation {
  const reject = async () => {
    throw new EngineError("unsupported", `The fake engine does not implement ${name}`);
  };
  return reject as unknown as Operation;
}
