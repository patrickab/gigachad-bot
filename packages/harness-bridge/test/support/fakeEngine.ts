// An in-memory fake of the `Engine` contract for tests of code built on top of an engine (e.g. `runRole`).
// - A test scripts the harnesses it lists and, per `send`, how the turn ends: a `TurnResult`, the assistant texts the
//   transcript holds for it, or an `EngineError` that `awaitTurn` rejects with
// - It records every `createSession` and `send` input for the test to observe
// - `handoff` answers `handoffResult`, or rejects `unsupported` while that is unset; `handoffCalls` records it
// - Turns end at once; the transcript is paged `transcriptPageSize` items at a time to exercise cursors
// - Operations a runner never needs reject `unsupported`
import {
  EngineError,
  type Capability,
  type Cursor,
  type Engine,
  type Harness,
  type HandoffResult,
  type HarnessId,
  type Page,
  type SessionId,
  type SessionSummary,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
} from "../../src/contract";

type CreateSessionInput = Parameters<Engine["createSession"]>[0];
type SendInput = Parameters<Engine["send"]>[1];

export type FakeTurn = {
  result: TurnResult;
  /** Assistant items the turn adds to the transcript, in order. */
  assistantTexts?: string[];
  /** When set, `awaitTurn` rejects with it instead of answering `result`. */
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
  transcriptPageSize = 2;

  private readonly scriptedTurns: FakeTurn[] = [];
  private readonly turns = new Map<TurnId, FakeTurn>();
  private readonly transcripts = new Map<SessionId, TranscriptItem[]>();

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
    this.transcripts.set(id, []);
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
    const transcript = this.requireTranscript(session);
    this.sendCalls.push({ session, input });
    const turnId = `turn-${this.sendCalls.length}` as TurnId;
    const turn = this.scriptedTurns.shift() ?? COMPLETED_TURN;
    this.turns.set(turnId, turn);
    for (const text of turn.assistantTexts ?? []) {
      const id = `item-${transcript.length + 1}`;
      transcript.push({ id, turn: turnId, at: new Date().toISOString(), type: "assistant", text });
    }
    return turnId;
  }

  async awaitTurn(turnId: TurnId): Promise<TurnResult> {
    const turn = this.turns.get(turnId);
    if (turn === undefined) throw new EngineError("not_found", `Unknown turn ${turnId}`);
    if (turn.awaitError !== undefined) throw turn.awaitError;
    return turn.result;
  }

  async transcript(session: SessionId, opts?: { cursor?: Cursor; limit?: number }): Promise<Page<TranscriptItem>> {
    const transcript = this.requireTranscript(session);
    const start = opts?.cursor === undefined ? 0 : Number(opts.cursor);
    const end = start + this.transcriptPageSize;
    const nextCursor = end < transcript.length ? (String(end) as Cursor) : null;
    return { items: transcript.slice(start, end), nextCursor };
  }

  async handoff(session: SessionId, input: Parameters<Engine["handoff"]>[1]): Promise<HandoffResult> {
    this.handoffCalls.push({ session, input });
    if (this.handoffResult === undefined) throw new EngineError("unsupported", "No handoff is scripted", "handoff");
    return this.handoffResult;
  }

  private requireTranscript(session: SessionId): TranscriptItem[] {
    const transcript = this.transcripts.get(session);
    if (transcript === undefined) throw new EngineError("not_found", `Unknown session ${session}`);
    return transcript;
  }

  modelRequests = unsupported<Engine["modelRequests"]>("modelRequests");
  resourceUsage = unsupported<Engine["resourceUsage"]>("resourceUsage");
  sessionUsage = unsupported<Engine["sessionUsage"]>("sessionUsage");
  getSession = unsupported<Engine["getSession"]>("getSession");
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
