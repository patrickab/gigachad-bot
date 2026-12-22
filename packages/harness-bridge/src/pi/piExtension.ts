// The Pi engine's own Pi extension, loaded into every Pi process the service starts (`--extension <this file>`).
// - Command `/harness-bridge-turn <key>`: appends the turn marker (contract `pi-engine-seams`, "Identity"), a `custom`
//   entry `harness-bridge.turn` with `data: { turn: <key> }`; the service sends it right before the prompt that starts
//   the turn, so the marker lies directly before the turn's user entry. Pi answers the prompt `handled` and emits
//   `entry_appended`
// - Command `/harness-bridge-turn-handled <key>`: appends the turn-handled record, a `custom` entry
//   `harness-bridge.turn-handled` with `data: { turn: <key> }`; the service sends it after Pi answered the turn's
//   prompt `handled` (no run started), so the file says the turn ended. It also ends the turn's opening, which no user
//   message took
// - Steer mark: every `user` message that is not the first message after a turn marker is a steer the agent read
//   (the engine starts every other user message as a turn of its own, behind a marker). Its `message_end` handler
//   appends `harness-bridge.steer` with the message's `timestamp`; Pi runs it before it appends the user entry, so the
//   mark lies right before it
//   (the opening message of a turn an injection starts is that custom message: it ends the opening without a mark).
//   A `system` message (Pi's loadout declaration, emitted before the turn's user message when the prompt or tools
//   changed) neither opens the turn nor ends its opening
// - Command `/harness-bridge-inject <json>`: sends an injected context (contract `pi-engine-seams`, "Identity") as
//   Pi's custom message `harness-bridge.injected-context`, its content the text verbatim, by the delivery the service
//   chose: `start` starts a run with it (right after a turn marker), `running` steers it into the run going on, or
//   starts a run of the same turn when Pi is between two of its runs, `idle` appends it without a run
// - Command `/harness-bridge-rewind <json>`: moves the session tree's leaf with Pi's `navigateTree` (no summary), then
//   appends the rewind record, a `custom` entry `harness-bridge.rewind` with `data: { request }`, whose `parentId` is
//   the new leaf (contract `pi-session-tree`). A file's leaf on load is its last line, so the record is what makes the
//   move survive a reload. Pi must be idle; a target Pi refuses throws before the record, so no record means no move.
//   The active tools stay as they were: Pi's `navigateTree` restores the tool loadout the target branch recorded,
//   which may hold a tool the session's current setup no longer grants (the launch's `--tools` decide them at start)
// - Pi lists the commands in `get_commands`: the engine's `commands` hides every name in `ENGINE_COMMANDS`, and
//   `runCommand` refuses them as unknown. A command registered here must be listed there
// - Import-free on purpose: Pi loads this file by path into its own process, where harness-bridge's package does not
//   resolve. The record types therefore repeat `TURN_MARKER_TYPE` / `STEER_MARK_TYPE` / `INJECTED_CONTEXT_TYPE` /
//   `TURN_HANDLED_TYPE` of `transcriptItems.ts`; they must stay equal
// - A further command or event handler of the engine is added here, inside `registerHarnessBridge`
// Its path is passed to `launch.ts` as an extension by the service's live sessions (`service/liveSession.ts`).

/** The prompt `/<TURN_MARKER_COMMAND> <key>` makes Pi append the turn marker of `key`. */
export const TURN_MARKER_COMMAND = "harness-bridge-turn";
const TURN_MARKER_TYPE = "harness-bridge.turn";
/** The prompt `/<TURN_HANDLED_COMMAND> <key>` makes Pi append the turn-handled record of `key`. */
export const TURN_HANDLED_COMMAND = "harness-bridge-turn-handled";
const TURN_HANDLED_TYPE = "harness-bridge.turn-handled";
const STEER_MARK_TYPE = "harness-bridge.steer";
/** The prompt `/<INJECT_COMMAND> <InjectCommandInput as JSON>` makes Pi take an injected context. */
export const INJECT_COMMAND = "harness-bridge-inject";
const INJECTED_CONTEXT_TYPE = "harness-bridge.injected-context";
/** The prompt `/<REWIND_COMMAND> <RewindCommandInput as JSON>` makes Pi move its leaf and record the move. */
export const REWIND_COMMAND = "harness-bridge-rewind";
export const REWIND_RECORD_TYPE = "harness-bridge.rewind";
/** The commands this extension registers: the engine's own, never offered to a consumer. */
export const ENGINE_COMMANDS: ReadonlySet<string> = new Set([
  TURN_MARKER_COMMAND,
  TURN_HANDLED_COMMAND,
  INJECT_COMMAND,
  REWIND_COMMAND,
]);

/** `target`: the entry `navigateTree` goes to; `request`: names the rewind record, so the service finds its own. */
export type RewindCommandInput = { target: string; request: string };
/** The `data` of a rewind record. */
export type RewindRecordData = { request: string };

/** How the injected context reaches the agent. */
export type InjectDelivery = "start" | "running" | "idle";
/** `details`: the stored record's details, `{ turn, text, summary, outcome, source, react }`. */
export type InjectCommandInput = { delivery: InjectDelivery; details: { text: string } & Record<string, unknown> };

type MessageEndEvent = { message: { role: string; timestamp?: number } };
type CommandContext = {
  isIdle(): boolean;
  navigateTree(targetId: string, options?: Record<string, unknown>): Promise<{ cancelled: boolean }>;
};
type CustomMessage = { customType: string; content: string; display: boolean; details: unknown };
type SendMessageOptions = { triggerTurn?: boolean; deliverAs?: "steer" };

/** The part of Pi's extension API this extension uses. */
type PiExtensionApi = {
  registerCommand(
    name: string,
    command: { description: string; handler(args: string, context: CommandContext): unknown },
  ): void;
  appendEntry(customType: string, data: unknown): void;
  sendMessage(message: CustomMessage, options?: SendMessageOptions): void;
  on(event: "message_end", handler: (event: MessageEndEvent) => unknown): void;
  getActiveTools(): string[];
  setActiveTools(toolNames: string[]): void;
};

export default function registerHarnessBridge(pi: PiExtensionApi): void {
  let isTurnOpening = false;
  pi.registerCommand(TURN_MARKER_COMMAND, {
    description: "harness-bridge: marks where the next turn starts",
    handler: (args) => {
      pi.appendEntry(TURN_MARKER_TYPE, { turn: args.trim() });
      isTurnOpening = true;
    },
  });
  pi.registerCommand(TURN_HANDLED_COMMAND, {
    description: "harness-bridge: records that the turn's message was handled without a run",
    handler: (args) => {
      pi.appendEntry(TURN_HANDLED_TYPE, { turn: args.trim() });
      isTurnOpening = false;
    },
  });
  pi.registerCommand(INJECT_COMMAND, {
    description: "harness-bridge: gives the agent an injected context",
    handler: (args, context) => {
      const { delivery, details } = JSON.parse(args) as InjectCommandInput;
      const message = { customType: INJECTED_CONTEXT_TYPE, content: details.text, display: true, details };
      pi.sendMessage(message, sendOptionsOf(delivery, context.isIdle()));
    },
  });
  pi.registerCommand(REWIND_COMMAND, {
    description: "harness-bridge: rewinds the conversation to an entry of the session tree",
    handler: async (args, context) => {
      const { target, request } = JSON.parse(args) as RewindCommandInput;
      const activeTools = pi.getActiveTools();
      const { cancelled } = await context.navigateTree(target);
      if (cancelled) throw new Error(`Pi cancelled the move to entry ${target}`);
      pi.setActiveTools(activeTools);
      const record: RewindRecordData = { request };
      pi.appendEntry(REWIND_RECORD_TYPE, record);
    },
  });
  pi.on("message_end", ({ message }) => {
    if (message.role === "system") return;
    const isOpeningMessage = isTurnOpening;
    isTurnOpening = false;
    const isSteer = message.role === "user" && !isOpeningMessage;
    if (isSteer) pi.appendEntry(STEER_MARK_TYPE, { timestamp: message.timestamp });
  });
}

/** Pi's delivery of a custom message for `delivery`; a running turn between two runs gets a run of its own. */
function sendOptionsOf(delivery: InjectDelivery, isPiIdle: boolean): SendMessageOptions {
  if (delivery === "start") return { triggerTurn: true };
  if (delivery === "idle") return { triggerTurn: false };
  return isPiIdle ? { triggerTurn: true } : { deliverAs: "steer" };
}
