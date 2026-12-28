// The Pi engine's own Pi extension, loaded into every Pi process the service starts (`--extension <this file>`).
// - Command `/harness-bridge-turn <key> [<message key as JSON>]`: appends the turn marker (contract `pi-engine-seams`,
//   "Identity"), a `custom` entry `harness-bridge.turn` with `data: { turn: <key>, messageKey? }`; the service sends it right before the prompt that starts
//   the turn, so the marker lies directly before the turn's user entry. Pi answers the prompt `handled` and emits
//   `entry_appended`
// - Command `/harness-bridge-turn-handled <key>`: appends the turn-handled record, a `custom` entry
//   `harness-bridge.turn-handled` with `data: { turn: <key> }`; the service sends it after Pi answered the turn's
//   prompt `handled` (no run started), so the file says the turn ended. It also ends the turn's opening, which no user
//   message took
// - Command `/harness-bridge-turn-refused`: the service sends it after Pi refused the prompt behind a marker. No run
//   settles then, so it closes the turn, or the next run Pi starts by itself would get no marker. Nothing is recorded
// - Steer mark: every `user` message that is not the first message after a turn marker is a steer the agent read
//   (the engine starts every other user message as a turn of its own, behind a marker). Its `message_end` handler
//   appends `harness-bridge.steer` with the message's `timestamp`; Pi runs it before it appends the user entry, so the
//   mark lies right before it
//   (the opening message of a turn an injection starts is that custom message: it ends the opening without a mark).
//   A `system` message (Pi's loadout declaration, emitted before the turn's user message when the prompt or tools
//   changed) neither opens the turn nor ends its opening
// - A run Pi starts by itself (an extension's message with `triggerTurn`) is a turn too: when no turn is open at its
//   `agent_start`, that handler appends a turn marker with a key of its own, which Pi awaits before the run's first
//   message. The service takes the turn over when it reads the marker (`LiveSession`). A turn is open from its marker
//   until `agent_settled`, so Pi's further runs of one turn (a retry, a follow-up) get no marker.
//   Limit: a run started from an `agent_settled` handler has its marker, but the service, which still sees Pi busy,
//   counts it to the turn before
// - Steer opening: Pi reads steers right after its `turn_end` handlers (a turn there is one model answer with its tool
//   calls), so that handler asks the service for the ones it holds, with an `input` dialog titled
//   `STEER_OPENING_TITLE`, and Pi waits. The service queues them in Pi, then answers (`service/turnControl.ts`). Not
//   asked after an answer that failed or was aborted: Pi reads no steer then
// - Step: the same ask's placeholder holds the step's tool calls (JSON of `StepCall[]`), which `service/stepHooks.ts`
//   puts to `RunHooks.afterStep`. Answered `STEP_STOP_ANSWER`, the handler appends `harness-bridge.step-stop` and
//   aborts the run: Pi 1.11 lets a `turn_end` handler ask for more turns, not for an end. The abort ends the run
//   with an empty aborted answer without a model request; the record makes the turn read completed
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
// - Command `/harness-bridge-btw <json>`: asks the session's model one question outside the conversation (`Engine.btw`)
//   and writes the answer to the file the input names, never an entry
//   - The core idea: reuse the agent's entire context and create output on cached input. So the request is the last
//     one the session sent (`context` handler: what the other extensions made of the conversation), then what the
//     conversation gained since, then the question, with the same session id, model, level, prompt and tools
//   - Before the first request of this process, or once a rewind or compaction dropped what it held, the session
//     file's own projection is asked instead
//   - Trap: the `context` handler must run last, so nothing may load a `context` extension after this one. A session
//     without a stored setup loads its discovered extensions later: their edits are missed, at the price of the cache
// - Images of nested calls: Pi hands the results of a script's calls only to the script, so a screenshot it does not
//   return would be lost to the user. The `tool_result` handler keeps their images and adds those the script's own
//   result lacks to its `details.nestedImages`: stored in the session file and shown, never sent to the model.
//   Pi resizes a large image after that handler, so the script may hold a smaller one: both count as the same image.
//   Only the latest `MAX_NESTED_IMAGES` are kept; `details.nestedImagesLeftOut` counts the others, for the transcript to say
// - Pi lists the commands in `get_commands`: the engine's `commands` hides every name in `ENGINE_COMMANDS`, and
//   `runCommand` refuses them as unknown. A command registered here must be listed there
// - No import but Pi's own packages, and those only while a question is asked or an image compared: Pi loads this file by path into its own
//   process, where harness-bridge's package does not resolve, and the service imports it for its constants. The record types therefore repeat `TURN_MARKER_TYPE` / `STEER_MARK_TYPE` / `INJECTED_CONTEXT_TYPE` /
//   `TURN_HANDLED_TYPE` / `STEP_STOP_TYPE` of `transcriptItems.ts`; they must stay equal
// - A further command or event handler of the engine is added here, inside `registerHarnessBridge`
// Its path is passed to `launch.ts` as an extension by the service's live sessions (`service/liveSession.ts`).

import type { AssistantMessage, Message, SystemMessage, ThinkingLevel, UserMessage } from "@earendil-works/pi-ai";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";

/** The prompt `/<TURN_MARKER_COMMAND> <key> [<message key as JSON>]` makes Pi append the turn marker of `key`. */
export const TURN_MARKER_COMMAND = "harness-bridge-turn";
const TURN_MARKER_TYPE = "harness-bridge.turn";
/** The prompt `/<TURN_HANDLED_COMMAND> <key>` makes Pi append the turn-handled record of `key`. */
export const TURN_HANDLED_COMMAND = "harness-bridge-turn-handled";
/** The prompt `/<TURN_REFUSED_COMMAND>` tells the extension that the marked turn starts no run. */
export const TURN_REFUSED_COMMAND = "harness-bridge-turn-refused";
const TURN_HANDLED_TYPE = "harness-bridge.turn-handled";
const STEER_MARK_TYPE = "harness-bridge.steer";
const STEP_STOP_TYPE = "harness-bridge.step-stop";
/** The prompt `/<INJECT_COMMAND> <InjectCommandInput as JSON>` makes Pi take an injected context. */
export const INJECT_COMMAND = "harness-bridge-inject";
const INJECTED_CONTEXT_TYPE = "harness-bridge.injected-context";
/** The prompt `/<REWIND_COMMAND> <RewindCommandInput as JSON>` makes Pi move its leaf and record the move. */
export const REWIND_COMMAND = "harness-bridge-rewind";
export const REWIND_RECORD_TYPE = "harness-bridge.rewind";
/** The prompt `/<BTW_COMMAND> <BtwCommandInput as JSON>` makes Pi answer a question outside the conversation. */
export const BTW_COMMAND = "harness-bridge-btw";
/** The title of the dialog that asks the service for the steers it holds; its answer says they are queued. */
export const STEER_OPENING_TITLE = "harness-bridge: steer opening";
/** The answer to a steer opening that ends the turn there. */
export const STEP_STOP_ANSWER = "stop";
/** The commands this extension registers: the engine's own, never offered to a consumer. */
export const ENGINE_COMMANDS: ReadonlySet<string> = new Set([
  TURN_MARKER_COMMAND,
  TURN_HANDLED_COMMAND,
  TURN_REFUSED_COMMAND,
  INJECT_COMMAND,
  REWIND_COMMAND,
  BTW_COMMAND,
]);

/** `target`: the entry `navigateTree` goes to; `request`: names the rewind record, so the service finds its own. */
export type RewindCommandInput = { target: string; request: string };
/** The `data` of a rewind record. */
export type RewindRecordData = { request: string };

/** How the injected context reaches the agent. */
export type InjectDelivery = "start" | "running" | "idle";
/** `details`: the stored record's details, `{ turn, text, summary, outcome, source, react }`. */
export type InjectCommandInput = { delivery: InjectDelivery; details: { text: string } & Record<string, unknown> };

/** `answerFile`: where the `BtwAnswer` goes, as JSON; it exists once the command's prompt is answered. */
export type BtwCommandInput = { content: UserMessage["content"]; answerFile: string };
export type BtwAnswer = { message: AssistantMessage } | { error: string };

type Projection = ReturnType<ExtensionContext["sessionManager"]["buildSessionProjection"]>;
type SessionMessage = Projection["messages"][number];
/** A request the session sent: its messages without the system ones, the system prompt, and the conversation it came from. */
type SentRequest = { messages: SessionMessage[]; systemPrompt: string; projection: Projection };

/** The most images of nested calls one result keeps, the latest ones: a script may take screenshots in a loop. */
const MAX_NESTED_IMAGES = 20;
const NO_NESTED_IMAGES: NestedImages = { images: [], leftOut: 0 };

/** One tool call of a step, as `RunStep.calls` lists it. */
export type StepCall = { callId: string; name: string; isError: boolean };

type TurnEndEvent = {
  message: { stopReason?: string; content?: { type: string; id?: string; name?: string }[] };
  toolResults: { toolCallId: string; isError: boolean }[];
};
type MessageEndEvent = { message: { role: string; timestamp?: number } };
type CommandContext = ExtensionContext & {
  navigateTree(targetId: string, options?: Record<string, unknown>): Promise<{ cancelled: boolean }>;
};
type ToolResultEvent = { toolCallId: string; parentToolCallId?: string; content: { type: string }[]; details?: unknown };
type ImageBlock = { type: "image"; data: string; mimeType: string };
/** Images of a call's nested calls; `leftOut`: how many earlier ones `MAX_NESTED_IMAGES` dropped. */
type NestedImages = { images: ImageBlock[]; leftOut: number };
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
  on(event: "agent_start" | "agent_settled", handler: () => unknown): void;
  on(event: "turn_end", handler: (event: TurnEndEvent, context: ExtensionContext) => Promise<void>): void;
  on(event: "tool_result", handler: (event: ToolResultEvent, context: ExtensionContext) => Promise<{ details: unknown } | undefined>): void;
  on(event: "message_end", handler: (event: MessageEndEvent) => unknown): void;
  on(event: "context", handler: (event: { messages: SessionMessage[] }, context: ExtensionContext) => unknown): void;
  getThinkingLevel(): ThinkingLevel | "off";
  getActiveTools(): string[];
  setActiveTools(toolNames: string[]): void;
};

export default function registerHarnessBridge(pi: PiExtensionApi): void {
  let isTurnOpen = false;
  let isTurnOpening = false;
  let lastSent: SentRequest | undefined;
  const openTurn = (key: string, messageKey?: string) => {
    pi.appendEntry(TURN_MARKER_TYPE, { turn: key, ...(messageKey === undefined ? {} : { messageKey }) });
    isTurnOpen = true;
    isTurnOpening = true;
  };
  pi.registerCommand(TURN_MARKER_COMMAND, {
    description: "harness-bridge: marks where the next turn starts",
    handler: (args) => {
      const [key = "", ...messageKeyParts] = args.trim().split(" ");
      const messageKeyJson = messageKeyParts.join(" ");
      openTurn(key, messageKeyJson === "" ? undefined : (JSON.parse(messageKeyJson) as string));
    },
  });
  const closeTurnWithoutRun = (context: ExtensionContext) => {
    isTurnOpening = false;
    // A handled command may have started a run, which then is this turn's
    if (context.isIdle()) isTurnOpen = false;
  };
  pi.registerCommand(TURN_HANDLED_COMMAND, {
    description: "harness-bridge: records that the turn's message was handled without a run",
    handler: (args, context) => {
      pi.appendEntry(TURN_HANDLED_TYPE, { turn: args.trim() });
      closeTurnWithoutRun(context);
    },
  });
  pi.registerCommand(TURN_REFUSED_COMMAND, {
    description: "harness-bridge: closes a turn whose message Pi refused",
    handler: (_args, context) => closeTurnWithoutRun(context),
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
  pi.registerCommand(BTW_COMMAND, {
    description: "harness-bridge: answers a question outside the conversation",
    handler: async (args, context) => {
      const { content, answerFile } = JSON.parse(args) as BtwCommandInput;
      const { writeFile } = await import("node:fs/promises");
      let answer: BtwAnswer;
      try {
        answer = { message: await askOutside(content, lastSent, pi.getThinkingLevel(), context) };
      } catch (error) {
        answer = { error: error instanceof Error ? error.message : String(error) };
      }
      await writeFile(answerFile, JSON.stringify(answer));
    },
  });
  pi.on("agent_start", () => {
    if (!isTurnOpen) openTurn(crypto.randomUUID());
  });
  const nestedImages = new Map<string, NestedImages>();
  pi.on("tool_result", async ({ toolCallId, parentToolCallId, content, details }, context) => {
    const ownImages = content.filter((block): block is ImageBlock => block.type === "image");
    const { images: fromCalls, leftOut } = nestedImages.get(toolCallId) ?? NO_NESTED_IMAGES;
    nestedImages.delete(toolCallId);
    if (parentToolCallId !== undefined) {
      const siblings = nestedImages.get(parentToolCallId) ?? NO_NESTED_IMAGES;
      const images = uniqueImages([...siblings.images, ...fromCalls, ...ownImages]);
      const kept = images.slice(-MAX_NESTED_IMAGES);
      const dropped = images.length - kept.length;
      nestedImages.set(parentToolCallId, { images: kept, leftOut: siblings.leftOut + leftOut + dropped });
      return undefined;
    }
    const shown = new Set(ownImages.map((image) => image.data));
    const isNew = ({ data }: ImageBlock) => !shown.has(data) && shown.add(data);
    const unreturned = fromCalls.filter(isNew);
    const missing: ImageBlock[] = [];
    for (const image of unreturned) {
      const resized = await resizedImage(image, context);
      if (resized === image || isNew(resized)) missing.push(resized);
    }
    if (missing.length === 0 && leftOut === 0) return undefined;
    const leftOutField = leftOut === 0 ? {} : { nestedImagesLeftOut: leftOut };
    return { details: { ...(details as object | undefined), nestedImages: missing, ...leftOutField } };
  });
  pi.on("agent_settled", () => {
    isTurnOpen = false;
    nestedImages.clear();
  });
  pi.on("turn_end", async (event, context) => {
    const { stopReason } = event.message;
    if (stopReason === "error" || stopReason === "aborted") return;
    const calls = JSON.stringify(stepCallsOf(event));
    const answer = await context.ui.input(STEER_OPENING_TITLE, calls, { signal: context.signal });
    if (answer !== STEP_STOP_ANSWER) return;
    pi.appendEntry(STEP_STOP_TYPE, {});
    context.abort();
  });
  pi.on("context", ({ messages }, context) => {
    const projection = context.sessionManager.buildSessionProjection();
    lastSent = { messages, systemPrompt: context.getSystemPrompt(), projection };
  });
  pi.on("message_end", ({ message }) => {
    if (message.role === "system") return;
    const isOpeningMessage = isTurnOpening;
    isTurnOpening = false;
    const isSteer = message.role === "user" && !isOpeningMessage;
    if (isSteer) pi.appendEntry(STEER_MARK_TYPE, { timestamp: message.timestamp });
  });
}

/** `images` without repeats, each at its latest place. */
function uniqueImages(images: readonly ImageBlock[]): ImageBlock[] {
  return [...new Map(images.toReversed().map((image) => [image.data, image])).values()].reverse();
}

/** The image as Pi hands it to the script, which it resizes only after the `tool_result` handlers; `image` itself where it fits. */
async function resizedImage(image: ImageBlock, context: ExtensionContext): Promise<ImageBlock> {
  const { resizeImage } = await import("@earendil-works/pi-coding-agent");
  const limits = context.model?.inputLimits?.images?.resize;
  const resized = await resizeImage(Buffer.from(image.data, "base64"), image.mimeType, limits);
  return resized?.wasResized ? { type: "image", data: resized.data, mimeType: resized.mimeType } : image;
}

/** The model's answer to `content` after the session's own context; nothing is recorded and no tool runs. */
async function askOutside(
  content: UserMessage["content"],
  lastSent: SentRequest | undefined,
  level: ThinkingLevel | "off",
  context: ExtensionContext,
): Promise<AssistantMessage> {
  if (context.model === undefined) throw new Error("The session has no model");
  const { convertToLlm } = await import("@earendil-works/pi-coding-agent");
  const sessionMessages = convertToLlm(await requestMessages(lastSent, context));
  const messages: Message[] = [...sessionMessages, { role: "user", content, timestamp: Date.now() }];
  const options = {
    sessionId: context.sessionManager.getSessionId(),
    reasoning: level === "off" ? undefined : level,
  };
  return context.modelRegistry.streamSimple(context.model, { messages }, options).result();
}

/** The messages of the session's next request as Pi would send them, system messages included. */
async function requestMessages(lastSent: SentRequest | undefined, context: ExtensionContext): Promise<SessionMessage[]> {
  const { getCurrentSystemMessage, getCurrentSystemPrompt } = await import("@earendil-works/pi-ai");
  const projection = context.sessionManager.buildSessionProjection();
  const sent = lastSent !== undefined && startsWith(projection, lastSent.projection) ? lastSent : undefined;
  const recorded = sent?.projection.messages ?? projection.messages;
  const systemPrompt = sent?.systemPrompt ?? context.getSystemPrompt();
  // A running run's newest messages may hold a tool call without its result, so only the request itself is reused.
  const since = sent !== undefined && context.isIdle() ? projection.messages.slice(recorded.length) : [];

  const recordedConversation = recorded.filter((message) => message.role !== "system");
  const conversation = sent?.messages ?? recordedConversation;
  const isEdited = JSON.stringify(conversation) !== JSON.stringify(recordedConversation);
  const head = getCurrentSystemMessage(recorded as Message[]);
  const isPromptForced = systemPrompt !== (getCurrentSystemPrompt(recorded as Message[]) ?? "");
  const forcedHead: SystemMessage = { role: "system", content: systemPrompt, toolsAdded: head?.toolsAdded, timestamp: head?.timestamp ?? 0 };
  // As Pi projects a request whose prompt or conversation an extension changed: one leading system message.
  const leading = isPromptForced ? [forcedHead] : head === undefined ? [] : [head];
  const request = isPromptForced || isEdited ? [...leading, ...conversation] : recorded;
  const hiddenTools = new Set((context as Partial<CommandPromptOptions>).getSystemPromptOptions?.().hiddenTools);
  return [...request, ...since].map((message) => withoutHiddenTools(message, hiddenTools));
}

/** Command handlers get the prompt's options too; the tools an extension keeps out of the declarations are in them. */
type CommandPromptOptions = { getSystemPromptOptions(): { hiddenTools?: string[] } };

/** Whether `projection` still begins with all of `earlier`: neither a rewind nor a compaction dropped any of it. */
function startsWith(projection: Projection, earlier: Projection): boolean {
  if (earlier.messages.length > projection.messages.length) return false;
  return earlier.entries.every((entry, index) => entry.sourceEntry.id === projection.entries[index]?.sourceEntry.id);
}

function withoutHiddenTools(message: SessionMessage, hidden: ReadonlySet<string>): SessionMessage {
  if (message.role !== "system" || hidden.size === 0) return message;
  const { toolsAdded, toolsRemoved, ...rest } = message;
  const added = toolsAdded?.filter((tool) => !hidden.has(tool.name)) ?? [];
  const removed = toolsRemoved?.filter((tool) => !hidden.has(tool.name)) ?? [];
  return {
    ...rest,
    ...(added.length > 0 ? { toolsAdded: added } : {}),
    ...(removed.length > 0 ? { toolsRemoved: removed } : {}),
  };
}

function stepCallsOf({ message, toolResults }: TurnEndEvent): StepCall[] {
  const toolCalls = (message.content ?? []).filter((block) => block.type === "toolCall");
  return toolCalls.map(({ id, name }) => {
    const isError = toolResults.some((result) => result.toolCallId === id && result.isError);
    return { callId: id!, name: name!, isError };
  });
}

/** Pi's delivery of a custom message for `delivery`; a running turn between two runs gets a run of its own. */
function sendOptionsOf(delivery: InjectDelivery, isPiIdle: boolean): SendMessageOptions {
  if (delivery === "start") return { triggerTurn: true };
  if (delivery === "idle") return { triggerTurn: false };
  return isPiIdle ? { triggerTurn: true } : { deliverAs: "steer" };
}
