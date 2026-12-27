// Wire shapes of the agent-thread routes (`/api/threads`, contract threads-http-api) and the thread socket's frames.
// - Route answers and bodies the schema declares are aliases of the generated types (`generated/openapi.ts`): the backend owns them
// - Hand-written, outside the schema: the socket frames. The engine data inside them (`EngineEvent`, `TranscriptItem`,
//   `ContextUsage`, ...) is derived from harness-bridge's contract (`packages/harness-bridge/src/contract.ts`, types only) as
//   `Wire` carries it over JSON; the routes answering it (items, history, context usage) declare loose JSON, so the api
//   module casts to these
// - `ThreadItem` is thread-view's engine-neutral item (re-exported by `lib/client/state/threadTypes.ts`); it lives here because
//   the legacy session route answers it directly (contract legacy-session-transcript)
// - Also pure rules every thread view shares: the catalog's model choice (thinking clamp, a stored retired Claude harness choice
//   mapped to Pi's `anthropic/<slug>`) and the readers of loose JSON
//   inside items (`shell` and `processExit` part content, Pi custom message text, a codemode call's script and nested calls)
import type { components } from "@/lib/client/generated/openapi"
import type * as engine from "harness-bridge/contract"
import { isRecord } from "@/lib/utils"

type Schemas = components["schemas"]

/** `Shape` with the keys `Keys` always present: the backend sends them (null when unset), the schema marks them optional for their default. */
type WithPresent<Shape, Keys extends keyof Shape> = Omit<Shape, Keys> & { [Key in Keys]-?: Exclude<Shape[Key], undefined> }

/** An engine type as JSON carries it: branded ids are plain strings, a Set is an array. */
type Wire<Engine> = [engine.Json] extends [Engine]
  ? Engine // `Json` is its own wire form, and mapping its recursion does not terminate
  : WireMember<Engine>

type WireMember<Engine> =
  Engine extends string ? (Exclude<keyof Engine, keyof string> extends never ? Engine : string)
  : Engine extends ReadonlySet<infer Member> ? Wire<Member>[]
  : { [Key in keyof Engine]: Wire<Engine[Key]> }

export type HarnessId = string
export type ModelId = string
export type ThreadId = string
export type TurnId = string
export type CheckpointId = string
/** Opaque resume point of an event stream: subscribing with it replays every event after it. */
export type Cursor = string

export type Json = engine.Json
export type Capability = engine.Capability
export type ThinkingLevel = engine.ThinkingLevel
export type ImageRef = Wire<engine.ImageRef>
export type TurnResult = Wire<engine.TurnResult>
export type NoticeLevel = engine.Notice["level"]
export type NoticeAction = Wire<engine.NoticeAction>
type InjectedContext = Wire<engine.InjectedContext>
/** A fold as the wire carries it, `from` / `to` being transcript item ids, an inclusive range; `ThreadContextFold` names them otherwise. */
export type WireContextFold = Wire<engine.ContextFold>
type EngineTranscriptItem = Wire<engine.TranscriptItem>
/** The engine's item as the backend sends it: a long tool output shortened, then `outputChars` tells how long it is. */
export type TranscriptItem =
  | Exclude<EngineTranscriptItem, { type: "tool_result" }>
  | (Extract<EngineTranscriptItem, { type: "tool_result" }> & { outputChars?: number })
export type ContextUsage = Wire<engine.ContextUsage>
export type DialogRequest = Wire<engine.DialogRequest>
export type ThreadActivity = Wire<engine.SessionActivity>
export type EngineEvent = Wire<engine.EngineEvent>

export type Model = Schemas["Model"]

/** An agent harness (Pi, Claude Code, Codex): a capability it lacks is hidden or disabled in the UI; `available` false: it cannot start threads now. */
export type Harness = Schemas["Harness"]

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

/** The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. */
export type Checkpoint = Schemas["Checkpoint"]

/** The thread's token and cost sums (`GET /threads/{id}/usage`); `costUsd` is null or absent when the harness reports none. */
export type ThreadUsage = WithPresent<Schemas["TokenUsage"], "costUsd">

/** A waiting message taken off the queue, to change and send again. */
export type TakenBackMessage = Schemas["TakenBackMessage"]

/** The model a thread runs: harness, model id and thinking level. */
export type ModelRef = WithPresent<Schemas["ModelRef"], "thinking">

/** What a new thread starts on without a model pick: the place resolver's one default, shaped like a `ModelRef`. */
export type ThreadDefaults = Schemas["NewThreadDefaults"]
/** The branches a new thread can start from, `current` preselected. */
export type ThreadBranches = Schemas["WorkspaceTargets"]

/** Why an agent does not work as described; `text` is ready to show. It never blocks a start. */
export type AgentIssue = Schemas["MissingLayerIssue"] | Schemas["SignInIssue"] | Schemas["UnappliedFieldIssue"]

/** An agent a new thread can start with (contract thread-agents); `source` may hold values this client does not know. */
export type AgentChoice = Schemas["AgentChoice"]

/** The agent of a thread; `name` as it was at the thread's start. */
export type ThreadAgent = WithPresent<Schemas["ThreadAgent"], "version">

/** A thread's record and what it resolves to now; `agent` is the record's, `issues` are today's. */
export type ThreadConfiguration = Omit<WithPresent<Schemas["ThreadConfiguration"], "issues">, "agent"> & { agent: ThreadAgent | null }

/** The name clients show where no agent was chosen. */
export const CODING_AGENT_NAME = "Coding"

/** The agent a thread's header names: its agent's stored name, else `Coding`; null where neither is true (a role or an imported thread). */
export function threadAgentName(summary: ThreadSummary): string | null {
  if (summary.agent) return summary.agent.name
  return summary.role || summary.imported ? null : CODING_AGENT_NAME
}

/** Whether the model is set by a place the user's most recently used model does not override: project, agent or thread. */
export function isModelSetByPlace({ modelPlace }: ThreadDefaults): boolean {
  return modelPlace === "project" || modelPlace === "agent" || modelPlace === "thread"
}

/** `waiting`: a dialog or secret request is open. */
export type ThreadStatus = "idle" | "running" | "failed" | "waiting"

/** A turn that waits for an answer still runs: the user can stop it, steer it or queue a follow-up. */
export const isTurnInProgress = (status: ThreadStatus) => status === "running" || status === "waiting"

/** An image a transcript item shows, `url` under `/api/threads`. */
export interface ThreadImage {
  url: string
  /** A small preview of it, absent for an image only its original is served of. */
  thumbUrl?: string
  mimeType: string
}

/** Where the whole of a shortened tool output is read (`fetchToolOutput`), and how long it is. */
export interface ShortenedOutput {
  threadId: ThreadId
  callId: string
  chars: number
}

export interface ToolResult {
  /** The tool's text output; its beginning and end when `shortened` is set. */
  content: string
  shortened?: ShortenedOutput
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
  /** Output a tool published for people only (`UiPart`), shown at its time. */
  | { kind: "uiPart"; callId: string; tool: string; at: string; content: Json }
)

/** The key of the turn that `firstItem` opens: a turn starts at each user item, or at the transcript's first item. */
export function threadTurnKey(firstItem: ThreadItem): string {
  return firstItem.kind === "user" ? firstItem.itemId : `before-${firstItem.itemId}`
}

/**
 * Tool output for people, never model context (contract gigachad-tool-server, "UI-only parts in a thread").
 * `at` is an ISO time.
 */
export type UiPart = Omit<Schemas["UiPartView"], "content"> & { content: Json }

/**
 * A thread as lists and headers show it; `role` is null or absent for a plain coding thread.
 * `harnessSessionId` is the harness's own id of the session (Pi's, Claude's), null or absent until the harness started it; the factory files a
 * thread's work under it. `isSupervisor`: it started a factory wave.
 * `imported` is set for a thread made from an old Pi or OMP session (contract imported-threads): its old history comes from `/history`.
 */
export type ThreadSummary = Omit<WithPresent<Schemas["ThreadSummary"], "role" | "parentThreadId" | "imported">, "model" | "isSupervisor" | "agent"> & { model: ModelRef; isSupervisor?: boolean; agent?: ThreadAgent | null }

/** The original session file (absolute `path`); `continuable` false: the engine refused it, so no engine action works on the thread. */
export type ImportedFrom = Schemas["ImportedFrom"]

/** Narrowed: the schema allows a hit without an `itemId` (the engine names no item), the search UI expects one. */
export type ThreadSearchResult = Omit<Schemas["ThreadSearchResult"], "hits"> & { hits: (Schemas["SearchHit"] & { itemId: string })[] }

/** A harness command (Pi `/compact`, extension commands). */
/** Narrowed: the schema allows a null `description`, the command menu expects text. */
export type ThreadCommand = Schemas["HarnessCommand"] & { description: string }

/** A text opening with a skill call, `$<name>`; whether a skill has that name is for the library or the session to say. */
export const SKILL_CALL = /^\s*\$((?=\S*[a-z])\w(?:[\w.-]*\w)?)(?=\s|$)/i

/** `text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it. */
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string {
  const name = SKILL_CALL.exec(text)?.[1]
  return name && commands.some((command) => command.name === `skill:${name}`) ? text.replace("$", "/skill:").trimStart() : text
}

/** A skill of the user's library, called as `$<name>`. */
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
  /** A `subscribe` is accepted and the stream stands: read now. `resumed`: the `subscribe` carried a cursor. */
  | { type: "subscribed"; threadId: ThreadId; resumed: boolean }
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
  /** The open decision asks changed: read `GET /api/decisions/asks` again. */
  | { type: "asks_changed" }
  /** The decided list changed: read it again. */
  | { type: "decided_changed" }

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
export const PLOT_UI_PART_TOOL = "show_plot"

/** The name of the plot a part's content shows, null for any other content; the figure is read apart (`fetchThreadPlot`). */
export function plotTitleOf(content: unknown): string | null {
  return isRecord(content) && typeof content.title === "string" ? content.title : null
}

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

export const ZETTELKASTEN_UI_PART_TOOL = "zettelkasten_write"

/** The zettelkasten note a part's content says was written, null for any other content. */
export function writtenNoteOf(content: unknown): { name: string; title: string; summary: string } | null {
  if (!isRecord(content)) return null
  const { name, title, summary } = content
  // A note written before the summary was sent has none
  return typeof name === "string" && typeof title === "string" ? { name, title, summary: typeof summary === "string" ? summary : "" } : null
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

// The first paragraph `heading` of harness-bridge's `messagePools/agentText.ts` writes
const POOL_MESSAGE_HEADING = /^(Message|Question|Answer) \S+ (?:to your question \S+ )?from (.+) in pool "[^"\n]*":\n\n/
const RETURNED_MESSAGE_HEADING = /^Returned \S+: your message \S+ never reached (.+) in pool "[^"\n]*"\. Its text:\n\n/

/** A message of another agent as people read it: who sent it, and its Markdown without the heading of ids; null for any other injection. */
export function poolMessageOf(item: InjectedContextItem): { label: string; markdown: string } | null {
  if (item.source.kind !== "toolServer") return null
  const withoutAddress = (member: string) => member.replace(/ \([^()\s]+\)$/, "")
  const received = POOL_MESSAGE_HEADING.exec(item.text)
  if (received) {
    const [heading, kind, sender] = received
    return { label: `${kind} from ${withoutAddress(sender)}`, markdown: item.text.slice(heading.length) }
  }
  const returned = RETURNED_MESSAGE_HEADING.exec(item.text)
  if (!returned) return null
  const [heading, recipient] = returned
  return { label: `Message never reached ${withoutAddress(recipient)}`, markdown: item.text.slice(heading.length) }
}

/** The one line an injected context shows: an ended process's name and how it ended, a message's sender, any other injection's summary. */
export function injectedContextLabel(item: InjectedContextItem): string {
  if (item.source.kind === "process") return `${item.source.name} · ${processEnding(item)}`
  return poolMessageOf(item)?.label ?? item.summary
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

/** One line for the user on a `factory-sync` message, whose wording agent-factory owns (`syncMessage`, `conflictText`). */
export function branchSyncTitle(text: string): string {
  // Only at the places the factory writes them: the diff below may hold the same words
  const isConflict = /^`[^`]+` moved, and this worktree conflicts with it/.test(text) || /^[^\n]*\n\nConflicts: /.test(text)
  if (isConflict) return "New changes conflict with this work, the agent resolves them"
  const files = /^Changed files that matter to your work:\n((?:- .*(?:\n|$))+)/m.exec(text)?.[1].trim().split("\n").length
  if (files === undefined) return "New changes were merged into this work"
  return `New changes were merged into this work: ${files} related ${files === 1 ? "file" : "files"}`
}

/** The text of a Pi custom message's `content`: a string, or the text blocks of a block list. */
export function piCustomText(content: unknown): string {
  if (typeof content === "string") return content
  if (!Array.isArray(content)) return ""
  return content.flatMap((block) => (isRecord(block) && block.type === "text" && typeof block.text === "string" ? [block.text] : [])).join("\n")
}
