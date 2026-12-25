// Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api) and the thread socket's frames.
// - Route answers and bodies the schema declares are aliases of the generated types (`generated/openapi.ts`): the backend owns them
// - Hand-written, outside the schema: the socket frames and the engine data inside them (`EngineEvent`, `TranscriptItem`,
//   `ContextUsage`, ...), a hand-kept copy of harness-bridge's `src/contract.ts` (`packages/harness-bridge/src/contract.ts`);
//   the routes answering them (items, history, context usage) declare loose JSON, so the api module casts to these
// - Copy differences, all forced by JSON: branded ids are plain strings, `Harness.capabilities` is an array, not a Set
// - `ThreadItem` is thread-view's engine-neutral item (re-exported by `lib/client/state/threadTypes.ts`); it lives here because
//   the legacy session route answers it directly (contract legacy-session-transcript)
// - Also pure rules every thread view shares: the catalog's model choice (thinking clamp, a stored retired Claude harness choice
//   mapped to Pi's `anthropic/<slug>`) and the readers of loose JSON
//   inside items (`shell` and `processExit` part content, Pi custom message text, a codemode call's script and nested calls)
import type { components } from "@/lib/client/generated/openapi"
import { isRecord } from "@/lib/utils"

type Schemas = components["schemas"]

/** `Shape` with the keys `Keys` always present: the backend sends them (null when unset), the schema marks them optional for their default. */
type WithPresent<Shape, Keys extends keyof Shape> = Omit<Shape, Keys> & { [Key in Keys]-?: Exclude<Shape[Key], undefined> }

export type HarnessId = string
export type ModelId = string
export type ThreadId = string
export type TurnId = string
export type CheckpointId = string
export type ImageId = string
/** Opaque resume point of an event stream: subscribing with it replays every event after it. */
export type Cursor = string

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json }

export type Capability =
  | "steer"
  | "queue"
  | "search"
  | "archive"
  | "pin"
  | "checkpoints"
  | "fork"
  | "contextUsage"
  | "usage"
  | "images"
  | "structuredOutput"
  /** The harness emits `status` and `notice` items itself. */
  | "statusItems"
  /** The harness folds ranges of its conversation into summaries, each a `context_folded` item. */
  | "contextFold"
  /** The harness prunes tool outputs from its context, each a `context_pruned` item. */
  | "contextPrune"
  /** Removing a turn can restore the workspace files; without it the removal is called with `restoreFiles: false`. */
  | "fileRestore"
  | "injectContext"
  /** Injected context reaches an idle thread without starting a turn. */
  | "idleContext"
  | "toolHooks"
  /** The event stream carries `activity` and `tool.output`. */
  | "liveProgress"

export type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"

export type Model = Schemas["Model"]

/** An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now. */
export type Harness = Schemas["Harness"]

/** harness-bridge's session as it arrives in `session.updated` events; lists and headers use `ThreadSummary`. */
export interface SessionSummary {
  id: ThreadId
  harness: HarnessId
  model: ModelId
  workspace: string
  title: string
  createdAt: string
  updatedAt: string
  status: "idle" | "running" | "failed"
  archived: boolean
  pinned: boolean
  /** Set for a subagent or a fork. */
  parent?: ThreadId
}

export interface TurnUsage {
  inputTokens: number
  outputTokens: number
  cacheReadTokens: number
  cacheWriteTokens: number
  costUsd: number | null
}

export type TurnResult =
  | { status: "completed"; output?: Json; usage: TurnUsage | null }
  | { status: "interrupted" }
  | { status: "failed"; reason: "error" | "output_invalid" | "output_missing"; message: string }

export interface ImageRef {
  id: ImageId
  mimeType: string
}

/** Who set a status line or raised a notice. */
export type ItemOrigin = { kind: "harness" } | { kind: "toolServer"; server: string }

/** `text: null`: the line with this `key` is cleared. */
export interface StatusLine {
  origin: ItemOrigin
  key: string
  text: string | null
}

export type NoticeAction = { label: string } & (
  /** Run as a harness command. */
  | { kind: "command"; name: string; args?: string }
  | { kind: "url"; url: string }
)

export type NoticeLevel = "info" | "warning" | "error"

export interface Notice {
  origin: ItemOrigin
  level: NoticeLevel
  text: string
  action?: NoticeAction
}

/** Who injected a context: a background process gigachad runs, a tool of a tool server, or gigachad itself. */
export type InjectionSource =
  | { kind: "process"; name: string }
  | { kind: "toolServer"; server: string }
  | { kind: "consumer"; name: string }

/** How the user should read an injection's summary. */
export type InjectionOutcome = "info" | "success" | "warning" | "error"

/** A text for the agent that did not come from the user (`text`), with a one-line `summary` for the user. */
export interface InjectedContext {
  text: string
  summary: string
  outcome: InjectionOutcome
  source: InjectionSource
  /** Whether the agent has to react: on an idle session `true` starts a turn. */
  react: boolean
}

export type TranscriptItem = { id: string; turn: TurnId; at: string } & (
  | { type: "user"; content: ({ type: "text"; text: string } | { type: "image"; image: ImageRef })[] }
  | { type: "assistant"; text: string }
  | { type: "reasoning"; text: string }
  /**
   * `parentCallId`: set on a nested call (a call another call's tool made, e.g. a codemode script's); its items lie
   * between its parent's call and result. A nested call's `input` is null when only its size was kept, its result's
   * `output` empty for a success, else the error text; a nested call without a result did not finish.
   */
  | { type: "tool_call"; callId: string; name: string; input: Json; parentCallId?: string }
  /** `diff`: the unified patch of the file change the call made. `card`: see `ToolResult`. `durationMs`: how long the tool ran. */
  | { type: "tool_result"; callId: string; output: string; isError: boolean; diff?: string; card?: Json; durationMs?: number; images?: ImageRef[]; parentCallId?: string }
  | { type: "subagent"; session: ThreadId; title: string }
  | { type: "native"; harness: HarnessId; kind: string; data: Json }
  | ({ type: "status" } & StatusLine)
  | ({ type: "notice" } & Notice)
  | ({ type: "context_folded" } & WireContextFold)
  /** `callIds`: the tool calls whose outputs left the context. */
  | { type: "context_pruned"; callIds: string[]; summary: string; freedTokens: number | null; freedTokensEstimated?: boolean }
  /** One per accepted `injectContext` call; never a `user` item. */
  | ({ type: "context_injected" } & InjectedContext)
)

/** A message sent as `steer` or `queue` (a follow-up) that the harness has not read yet. */
export type PendingMessage = Schemas["PendingMessage"]

/** Where the thread's context tokens go (`GET /threads/{id}/context-breakdown`); `estimated` parts are not measured. */
export type ContextBreakdown = Schemas["ContextBreakdown"]

/** A tool server's status line set now on a thread (`GET /threads/{id}/tool-status`); a cleared line is absent. */
export type ToolStatusLine = Schemas["StatusLineView"]

/** A tool server's notice as the `tool_notice` frame relays it; `id` is unique per notice. */
export interface ToolNotice {
  id: string
  level: NoticeLevel
  text: string
  action?: NoticeAction
  at: string
}

export interface ContextUsage {
  usedTokens: number
  windowTokens: number | null
}

/** The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. */
export type Checkpoint = Schemas["Checkpoint"]

/** The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. */
export type ThreadUsage = WithPresent<Schemas["TokenUsage"], "costUsd">

/** One quota meter of a harness; `resetsAt` is an ISO time. */
export type UsageMeter = Schemas["UsageMeter"]

/** `kind` input covers Pi's editor dialog too (`multiline`). */
export type DialogRequest = {
  requestId: string
  session: ThreadId
  title: string
  message: string | null
  timeoutMs: number | null
} & (
  | { kind: "select"; options: string[] }
  | { kind: "confirm" }
  | { kind: "input"; placeholder: string | null; prefill: string | null; multiline: boolean }
)

export type EngineEvent = { cursor: Cursor; session: ThreadId; at: string } & (
  | { type: "session.updated"; summary: SessionSummary }
  | { type: "item.added" | "item.updated"; item: TranscriptItem }
  | { type: "turn.started"; turn: TurnId }
  | { type: "turn.ended"; turn: TurnId; result: TurnResult }
  | { type: "context.usage"; usage: ContextUsage }
  | { type: "dialog.requested"; request: DialogRequest }
  | { type: "dialog.ended"; requestId: string; outcome: "answered" | "cancelled" | "timed_out" }
  /** The whole list of messages waiting for delivery, oldest first; `[]` once drained. */
  | { type: "pending.updated"; pending: PendingMessage[] }
  /** What the running thread does right now; replaced whole by the next one, null once nothing. Every subscription starts with the current one. */
  | { type: "activity"; activity: ThreadActivity | null }
  /** The end of a running call's output so far, as `activity`; null once the call ended. */
  | { type: "tool.output"; callId: string; output: string | null }
)

export type ThreadActivity = { since: string } & (
  | { kind: "waiting" | "thinking" | "writing" | "compacting" }
  /** The model writes the input of a call of tool `name`. */
  | { kind: "calling"; name: string }
  /** `startedAt`: when each call began, by call id; absent from an engine service of before. */
  | { kind: "tools"; callIds: string[]; startedAt?: Record<string, string> }
  | { kind: "retrying"; attempt: number; maxAttempts: number; retryAt: string; error: string }
)

/** A waiting message taken off the queue, to change and send again. */
export type TakenBackMessage = Schemas["TakenBackMessage"]

/** The model a thread runs: harness, model id and thinking level. */
export type ModelRef = WithPresent<Schemas["ModelRef"], "thinking">

/** What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`. */
export type ThreadDefaults = Schemas["NewThreadDefaults"]
/** The branches a new thread can start from, `current` preselected. */
export type ThreadBranches = Schemas["WorkspaceTargets"]

/** `waiting`: a dialog or secret request is open. */
export type ThreadStatus = "idle" | "running" | "failed" | "waiting"

/** A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. */
export const isTurnInProgress = (status: ThreadStatus) => status === "running" || status === "waiting"

/** An image a transcript item shows, `url` under `/api/threads`. */
export interface ThreadImage {
  url: string
  mimeType: string
}

export interface ToolResult {
  content: string
  isError: boolean
  images: ThreadImage[]
  /** The unified patch of the file change the call made. */
  diff?: string
  /** What the tool offers people to show in place of `content`, never read by the agent; absent when it gave none. */
  card?: Json
  /** How long the tool ran, without the model's time; absent when it did not run or none was kept. */
  durationMs?: number
}

/** The browser tool's name however a harness prefixes it: `browser`, `mcp__gigachad__browser`, `gigachad.browser`. */
const BROWSER_TOOL_NAME = /(^|__|[.:/])browser$/

export const isBrowserTool = (toolName: string) => BROWSER_TOOL_NAME.test(toolName)

/** A call another tool call made while it ran (a codemode script's call); `args` null when only their size was kept. */
export interface NestedToolCall {
  callId: string
  /** The call whose tool made it: the agent's own call or, deeper down, another nested call. */
  parentCallId: string
  toolName: string
  args: Json
  /** Absent: the call did not finish. `content` is empty for a success, the error text for a failure. */
  result?: Pick<ToolResult, "content" | "isError">
}

interface ItemBase {
  itemId: string
  /** The checkpoint of the item's turn: rewinding to it keeps the item. Absent while the turn has none. */
  checkpointId?: string
  /** The engine turn of the item; absent on UI-only parts and legacy-session items. */
  turnId?: TurnId
}

/** A range of the conversation the harness folded into `summary`; `children` are the earlier folds it covers, oldest first. */
export type ThreadContextFold = {
  fromItemId: string
  toItemId: string
  summary: string
  freedTokens: number | null
  /** True when `freedTokens` was converted from characters, not counted by the harness. */
  freedTokensEstimated?: boolean
  title?: string
  /** Decisions and user constraints kept verbatim, oldest first. */
  ledger?: string[]
  children?: ThreadContextFold[]
}

/** A fold as the wire carries it, `from` / `to` being transcript item ids, an inclusive range; `ThreadContextFold` names them otherwise. */
export type WireContextFold = Omit<ThreadContextFold, "fromItemId" | "toItemId" | "children"> & { from: string; to: string; children?: WireContextFold[] }

/** The engine-neutral transcript item every agent view renders (contract thread-view). */
export type ThreadItem = ItemBase & (
  /** `contextLabels`: the labels of the context references stripped from `text`. */
  | { kind: "user"; text: string; images: ThreadImage[]; contextLabels: string[] }
  | { kind: "assistant"; text: string }
  | { kind: "reasoning"; text: string }
  /**
   * `result` is absent until the tool's result arrives; `liveOutput` is what the running tool printed so far, when known. `nestedCalls`: every call the tool made, of all depths, each
   * followed by the calls it made, siblings in start order; absent when it made none.
   */
  | { kind: "toolCall"; callId: string; toolName: string; args: Json; result?: ToolResult; liveOutput?: string; startedAt?: string; nestedCalls?: NestedToolCall[] }
  /** `status` is null until a summary of the child thread is known. */
  | { kind: "subagent"; childThreadId?: string; label: string; status: ThreadStatus | null }
  | { kind: "notice"; level: NoticeLevel; text: string }
  /** The harness folded the items `fromItemId` to `toItemId` (inclusive) into `summary`. */
  | ({ kind: "contextFolded" } & ThreadContextFold)
  /** The harness pruned the outputs of the tool calls `callIds` from its context. */
  | { kind: "contextPruned"; callIds: string[]; summary: string; freedTokens: number | null; freedTokensEstimated?: boolean }
  /** Context given to the agent by someone other than the user; `processExit`: the ended process's output part paired with it. */
  | ({ kind: "contextInjected"; processExit?: ProcessExit } & Omit<InjectedContext, "react">)
  /** A harness-specific item passed through, e.g. Pi's `custom/<customType>` extension messages. */
  | { kind: "harness"; harness: string; type: string; payload: Json }
  /** Output a tool published for people only (`UiPart`), shown after its tool call, else at its time. */
  | { kind: "uiPart"; tool: string; toolCallId: string | null; at: string; content: Json }
)

/**
 * Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
 * `toolCallId` is null for output published after its call returned; `at` is an ISO time.
 */
export type UiPart = Omit<Schemas["UiPartView"], "content"> & { content: Json }

/**
 * A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
 * `harnessSessionId` is the harness's own id of the session (Pi's, Claude's), null or absent until the harness started it; the factory files a
 * thread's work under it. `isSupervisor`: it started a factory wave.
 * `imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.
 */
export type ThreadSummary = Omit<WithPresent<Schemas["ThreadSummary"], "role" | "parentThreadId" | "imported">, "model" | "isSupervisor"> & { model: ModelRef; isSupervisor?: boolean }

/** The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on the thread. */
export type ImportedFrom = Schemas["ImportedFrom"]

/** Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one. */
export type ThreadSearchResult = Omit<Schemas["ThreadSearchResult"], "hits"> & { hits: (Schemas["SearchHit"] & { itemId: string })[] }

/** A harness command (Pi `/compact`, extension commands). */
/** Narrowed: the schema allows a null `description`, the command menu expects text. */
export type ThreadCommand = Schemas["HarnessCommand"] & { description: string }

/** A skill of the user's library, called as `/skill:<name>`. */
export type SkillSummary = Schemas["SkillSummary"]

/** `prompt` starts a turn, `steer` lands in the running one, `followUp` waits for it to end. */
export type SendMode = Schemas["SendBody"]["mode"]

/** An image the user attaches to a message, its bytes base64-encoded. */
export type OutgoingImage = Schemas["OutgoingImage"]

/** A thread's factory workspace (`workspace` null: it has none) and its live preview (contract thread-workspaces). */
export type ThreadWorkspaceState = Schemas["ThreadWorkspaceState"]

/** The factory workspace a thread works in: its branch, folder and state, the conflict, landing and review it has, what the backend does next by itself (`follow_up`). */
export type ThreadWorkspace = Schemas["ThreadWorkspace"]

/** A workspace's preview: `url` is what the browser frames, `agent_url` what the agent reaches; `app` offers it as the whole window. */
export type WorkspacePreview = Schemas["WorkspacePreview"]

export type ThreadClientFrame =
  | { type: "subscribe"; threadId: ThreadId; cursor?: Cursor }
  | { type: "unsubscribe"; threadId: ThreadId }

export type ThreadServerFrame =
  | { type: "event"; threadId: ThreadId; event: EngineEvent }
  /** The cursor expired: read `items` again and subscribe without a cursor. */
  | { type: "resync"; threadId: ThreadId }
  /** A subscribe was refused: 404 not owned or unknown, 503 engine down. */
  | { type: "error"; threadId: ThreadId; status: number; message: string }
  /** Summaries of these threads changed: lists read `GET /api/threads` again. */
  | { type: "threads_changed"; threadIds: ThreadId[] }
  /** The thread's open secret requests changed: read `GET /{id}/secrets` again. */
  | { type: "secrets_changed"; threadId: ThreadId }
  /** The thread's UI-only parts changed: read `GET /{id}/ui-parts` again. */
  | { type: "ui_parts_changed"; threadId: ThreadId }
  /** The thread's tool-server status lines changed: read `GET /{id}/tool-status` again. */
  | { type: "tool_status_changed"; threadId: ThreadId }
  /** A tool server raised a notice on the thread; shown live, never stored. */
  | { type: "tool_notice"; threadId: ThreadId; notice: ToolNotice }

/** A secret an agent asked for, open until the user answers it with a reference or declines it (gigachad's, not the engine's). */
export type OpenSecretRequest = Schemas["SecretRequestView"]

// ---- The harness catalog's model rules, shared by every model picker (desktop thread view, Pi tab, phone)

const DEFAULT_THINKING = "medium"

/** `level` if `levels` offers it, else medium, else the highest offered. Any level for a model without reasoning (Pi turns thinking off). */
export function clampThinking(level: string, levels: string[]): string {
  if (levels.length === 0 || levels.includes(level)) return level
  return levels.includes(DEFAULT_THINKING) ? DEFAULT_THINKING : levels[levels.length - 1]
}

/** `model` of `harness` at `thinking` (medium when none), clamped to the model's ladder; null for a model without reasoning. */
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef {
  const levels = model.thinkingLevels
  return { harness: harness.id, model: model.id, thinking: levels.length === 0 ? null : clampThinking(thinking ?? DEFAULT_THINKING, levels) }
}

/** The engine's id of Pi as gigachad runs it: bare, loading only what the thread's role lists. */
export const PI_HARNESS = "pi-bare"

/** The model id a harness lists for "its own pick" (Pi's default): names no model, so it is never offered or chosen by itself. */
export const INHERITED_MODEL = "default"

/** A harness's first model that names a model, else its first. */
export function firstNamedModel(harness: Harness): Model | undefined {
  return harness.models.find(({ id }) => id !== INHERITED_MODEL) ?? harness.models[0]
}

/** Engine harness ids gigachad starts threads on end in this: the bare ones (no engine system prompt or tools). */
const BARE_HARNESS_SUFFIX = "-bare"

/** Harnesses a thread may start on or switch to: bare, available, with models. */
export function selectableHarnesses(harnesses: Harness[]): Harness[] {
  return harnesses.filter((harness) => harness.id.endsWith(BARE_HARNESS_SUFFIX) && harness.available !== false && harness.models.length > 0)
}

/** The retired Claude harness: Pi serves its models under the provider `anthropic`. */
const RETIRED_CLAUDE_HARNESS = "claude-bare"
const CLAUDE_PROVIDER_ON_PI = "anthropic"

/**
 * A stored model choice as Pi serves it: a choice on the retired Claude harness becomes Pi's listed `anthropic/<slug>`.
 *
 * - Its thinking is kept when the Pi model offers it, else dropped
 * - Null when Pi lists no such model; any other choice is returned unchanged
 */
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null {
  if (choice.harness !== RETIRED_CLAUDE_HARNESS) return choice
  const piModelId = `${CLAUDE_PROVIDER_ON_PI}/${choice.model}`
  const piModel = harnesses.find(({ id }) => id === PI_HARNESS)?.models.find(({ id }) => id === piModelId)
  if (!piModel) return null
  const isThinkingOffered = choice.thinking !== null && piModel.thinkingLevels.includes(choice.thinking)
  return { harness: PI_HARNESS, model: piModel.id, thinking: isThinkingOffered ? choice.thinking : null }
}

// ---- Readers of loose JSON inside items, shared by the desktop and the phone transcript

/** The tool name of the UI-only part a thread's `!`/`!!` run records. */
export const SHELL_UI_PART_TOOL = "shell"

/** A `!`/`!!` run as its `shell` UI-only part records it (contract pi-tab-threads, "Shell commands"). */
export interface ShellRun {
  command: string
  output: string
  /** Null when the run was killed for its timeout. */
  exitCode: number | null
  truncated: boolean
  context: boolean
  contextPending: boolean
}

/** The run a `shell` part's content holds; null for content without a command. */
export function shellRunOf(content: unknown): ShellRun | null {
  if (!isRecord(content) || typeof content.command !== "string") return null
  return {
    command: content.command,
    output: typeof content.output === "string" ? content.output : "",
    exitCode: typeof content.exitCode === "number" ? content.exitCode : null,
    truncated: content.truncated === true,
    context: content.context === true,
    contextPending: content.contextPending === true,
  }
}

/** The tool whose UI-only parts are widgets: HTML pages the agent shows the user. */
export const WIDGET_UI_PART_TOOL = "show_widget"
export const PREVIEW_UI_PART_TOOL = "show_preview"

/** A file of the thread's working directory the agent showed, by its absolute path. */
export interface ShownFilePreview {
  title: string
  file: string
}

export function filePreviewOf(content: unknown): ShownFilePreview | null {
  if (!isRecord(content)) return null
  const { title, file } = content
  return typeof title === "string" && typeof file === "string" ? { title, file } : null
}

export const WIDGET_ERROR_UI_PART_TOOL = "widget_error"

/** A script error of a widget; pending until the thread's next message takes it to the agent. */
export interface ThreadWidgetError {
  title: string
  message: string
  isPending: boolean
}

export function widgetErrorOf(content: unknown): ThreadWidgetError | null {
  if (!isRecord(content)) return null
  const { title, message, contextPending } = content
  return typeof title === "string" && typeof message === "string" ? { title, message, isPending: contextPending === true } : null
}

/** One version of a widget; `widget` is its id in the thread, the newest version counts. */
export interface ThreadWidget {
  widget: string
  title: string
  html: string
}

/** The widget version a part's content holds, null for any other content. */
export function widgetOf(content: unknown): ThreadWidget | null {
  if (!isRecord(content)) return null
  const { widget, title, html } = content
  const isWidget = typeof widget === "string" && typeof title === "string" && typeof html === "string"
  return isWidget ? { widget, title, html } : null
}

/** The newest version of every widget, by id. */
export function newestWidgets(parts: readonly UiPart[]): Map<string, ThreadWidget> {
  const widgets = parts.flatMap((part) => (part.tool === WIDGET_UI_PART_TOOL ? widgetOf(part.content) ?? [] : []))
  return new Map(widgets.map((widget) => [widget.widget, widget]))
}

/** The files the agent showed, each with its newest title. */
export function shownFiles(parts: readonly UiPart[]): ShownFilePreview[] {
  const previews = parts.flatMap((part) => (part.tool === PREVIEW_UI_PART_TOOL ? filePreviewOf(part.content) ?? [] : []))
  return [...new Map(previews.map((preview) => [preview.file, preview])).values()]
}

/** The tool name of the UI-only parts of the `terminal` tool, among them each ended background process's `processExit` part. */
export const TERMINAL_UI_PART_TOOL = "terminal"

/** A background process's end as its `processExit` part records it (contract engine-choice, "A background process that ended"). */
export interface ProcessExit {
  /** The process's name as the terminal tool lists it. */
  process: string
  /** `"0"`, the non-zero exit code, or `"lost"`. */
  exit: string
  /** The last lines of its output, masked; for people only. */
  output: string
}

/** The end a `processExit` part's content holds; null for any other content. */
export function processExitOf(content: unknown): ProcessExit | null {
  if (!isRecord(content) || content.type !== "processExit") return null
  if (typeof content.process !== "string" || typeof content.exit !== "string") return null
  return { process: content.process, exit: content.exit, output: typeof content.output === "string" ? content.output : "" }
}

type InjectedContextItem = Extract<ThreadItem, { kind: "contextInjected" }>

/** How an ended process's row words its end: from its paired part's exit, else from the item's outcome. */
function processEnding(item: InjectedContextItem): string {
  const exit = item.processExit?.exit
  if (exit === undefined) return item.outcome === "success" ? "finished" : "failed"
  if (exit === "0") return "finished"
  if (exit === "lost") return "lost, no exit code"
  return `failed, exit code ${exit}`
}

/** The one line an injected context shows: an ended process's name and how it ended, any other injection's summary. */
export function injectedContextLabel(item: InjectedContextItem): string {
  return item.source.kind === "process" ? `${item.source.name} · ${processEnding(item)}` : item.summary
}

/** The tool of Pi's codemode: its call runs a JavaScript script (`{ code }`) whose calls are the call's nested calls. */
export const CODEMODE_TOOL = "codemode"

/** The script of a codemode call; null for any other call or arguments without a script. */
export function codemodeScriptOf(toolName: string, args: unknown): string | null {
  if (toolName !== CODEMODE_TOOL || !isRecord(args) || typeof args.code !== "string") return null
  return args.code
}

export type NestedCallState = "succeeded" | "failed" | "unfinished"

/** How a nested call ended: no result means it never finished (contract codemode-calls). */
export function nestedCallState(call: NestedToolCall): NestedCallState {
  if (!call.result) return "unfinished"
  return call.result.isError ? "failed" : "succeeded"
}

/** Each nested call's depth below the row's own call: 0 for a call the row's tool made itself. */
export function nestedCallDepths(calls: readonly NestedToolCall[]): Map<string, number> {
  const depths = new Map<string, number>()
  for (const call of calls) depths.set(call.callId, (depths.get(call.parentCallId) ?? -1) + 1)
  return depths
}

/** The text of a Pi custom message's `content`: a string, or the text blocks of a block list. */
export function piCustomText(content: unknown): string {
  if (typeof content === "string") return content
  if (!Array.isArray(content)) return ""
  return content.flatMap((block) => (isRecord(block) && block.type === "text" && typeof block.text === "string" ? [block.text] : [])).join("\n")
}
