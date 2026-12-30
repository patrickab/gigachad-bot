// Types of agent threads, conversations with a coding agent, as the backend and its thread socket send them, and the rules every
// thread view shares: which model a thread can run, and how tool output and messages in a transcript are read.
import type { components } from "@/lib/client/generated/openapi"
import type * as engine from "harness-bridge/contract"
import { isRecord } from "@/lib/utils"

type Schemas = components["schemas"]

/** An engine type as JSON carries it: branded ids are plain strings, a Set is an array. */
type Wire<Engine> = [engine.Json] extends [Engine]
  ? Engine // `Json` is its own wire form, and mapping its recursion does not terminate
  : WireMember<Engine>

type WireMember<Engine> =
  Engine extends string ? (Exclude<keyof Engine, keyof string> extends never ? Engine : string)
  : Engine extends ReadonlySet<infer Member> ? Wire<Member>[]
  : { [Key in keyof Engine]: Wire<Engine[Key]> }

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
/** A fold of the transcript items `from` to `to`, both included. */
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

/** An agent program such as Pi and what it can do; `available` false: it cannot start threads now. */
export type Harness = Schemas["Harness"]

/** A message to a running thread that the agent has not read yet. */
export type PendingMessage = Schemas["PendingMessage"]

/** Where the thread's context tokens go; `estimated` parts are not measured. */
export type ContextBreakdown = Schemas["ContextBreakdown"]

/** A status line a tool server set on a thread. */
export type ToolStatusLine = Schemas["StatusLine"]

/** A tool server's notice; `id` is unique per notice. */
export interface ToolNotice {
  id: string
  level: NoticeLevel
  text: string
  action?: NoticeAction
  at: string
}

/** The state captured when `turn` completed: rewinding to it keeps that turn and drops every later one. */
export type Checkpoint = Schemas["Checkpoint"]

/** The thread's token and cost sums; `costUsd` is null when the harness reports none. */
export type ThreadUsage = Schemas["TokenUsage"]

/** A waiting message taken off the queue, to change and send again. */
export type TakenBackMessage = Schemas["TakenBackMessage"]

/** The model a thread runs; `thinking` is null for the harness's own level. */
export type ModelRef = Schemas["ModelRef-Output"]

/** What a new thread starts on without a model pick; `modelPlace` is the place whose settings chose the model. */
export type ThreadDefaults = Schemas["NewThreadDefaults"]

/** The branches a new thread can start from, `current` preselected. */
export type ThreadBranches = Schemas["WorkspaceTargets"]

/** Why an agent does not work as described; `text` is ready to show. It never blocks a start. */
export type AgentIssue = Schemas["MissingLayerIssue"] | Schemas["SignInIssue"] | Schemas["UnappliedFieldIssue"]

/** An agent a new thread can start with; `source` may hold values this client does not know. */
export type AgentChoice = Schemas["AgentChoice"]

/** The agent of a thread; `name` as it was at the thread's start. */
export type ThreadAgent = Schemas["ThreadAgent-Output"]

/** What a thread was started with and what that means now; `agent` is as at the start, `issues` are today's. */
export type ThreadConfiguration = Schemas["ThreadConfiguration"]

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

/** Matches `browser`, `mcp__gigachad__browser` and `gigachad.browser`. */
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
  title?: string
  /** Decisions and user constraints kept verbatim, oldest first. */
  ledger?: string[]
  children?: ThreadContextFold[]
}

/** One item of a transcript as every agent view shows it, whatever harness ran the thread. */
export type ThreadItem = ItemBase & (
  /** `contextLabels`: the labels of the context references stripped from `text`. */
  | { kind: "user"; text: string; images: ThreadImage[]; contextLabels: string[] }
  | { kind: "assistant"; text: string }
  | { kind: "reasoning"; text: string }
  /**
   * `result` is absent until the tool's result arrives; `liveOutput` is what the running tool printed so far, when known.
   * `nestedCalls`: the calls the tool made, of all depths, each followed by the calls it made; absent when it made none.
   * `calledAt`: absent on legacy-session items.
   */
  | { kind: "toolCall"; callId: string; toolName: string; args: Json; calledAt?: string; result?: ToolResult; liveOutput?: string; startedAt?: string; nestedCalls?: NestedToolCall[] }
  | { kind: "notice"; level: NoticeLevel; text: string }
  /** The harness folded the items `fromItemId` to `toItemId` (inclusive) into `summary`. */
  | ({ kind: "contextFolded" } & ThreadContextFold)
  /** The harness pruned the outputs of the tool calls `callIds` from its context. */
  | { kind: "contextPruned"; callIds: string[]; summary: string; freedTokens: number | null }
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

/** Tool output for people, which the agent never reads; `at` is an ISO time. */
export type UiPart = Omit<Schemas["UiPart"], "content"> & { content: Json }

/** What a session's agent reported: `status` its bottom line, `done` Markdown; `answeredAt`: when the user next wrote to it. */
export type SessionLogEntry = Schemas["SessionLogEntry"]
/** What a session's agent left to the user; open until `answeredAt` is set. */
export type SessionDecision = Schemas["SessionDecision"]
/** A session's newest report and how many decisions call for the user. */
export type Briefing = Schemas["Briefing"]
/** Reports newest first, decisions oldest first. */
export type SessionLog = Schemas["SessionLogAnswer"]


/** What a backend older than this page leaves out of a thread's summary. */
type FieldsUnknownToOlderBackends = "agent" | "harnessSessionId" | "isSupervisor"

/**
 * A thread as lists and headers show it.
 * - `role` is null for a plain coding thread
 * - `harnessSessionId` is the harness's own id of the session, null until the harness started it
 * - `isSupervisor`: it started a factory wave
 * - `imported` is set for a thread made from an old Pi or OMP session
 */
export type ThreadSummary = Omit<Schemas["ThreadSummary"], FieldsUnknownToOlderBackends> & Partial<Pick<Schemas["ThreadSummary"], FieldsUnknownToOlderBackends>>

/** The original session file (absolute `path`); `continuable` false: the thread can only be read. */
export type ImportedFrom = Schemas["ImportedFrom"]

/** The hits of a search in one thread; a hit's `itemId` is null when the engine names no item. */
export type ThreadSearchResult = Schemas["ThreadSearchResult"]

/** A command of the harness or its extensions, such as Pi's `/compact`; `description` is empty when it has none. */
export type ThreadCommand = Schemas["HarnessCommand"] & { description: string }

/** Matches a text that opens with `$<name>`, whether or not a skill has that name. */
export const SKILL_CALL = /^\s*\$((?=\S*[a-z])\w(?:[\w.-]*\w)?)(?=\s|$)/i

/** `text` with a `$<name>` call of a skill only the session itself offers as `/skill:<name>`, how the harness expands it. */
export function sessionSkillText(text: string, commands: readonly Pick<ThreadCommand, "name">[]): string {
  const name = SKILL_CALL.exec(text)?.[1]
  return name && commands.some((command) => command.name === `skill:${name}`) ? text.replace("$", "/skill:").trimStart() : text
}

/** A skill of the user's library, called as `$<name>`. */
export type SkillSummary = Schemas["SkillSummary"]

/** `prompt` starts a turn, `steer` goes into the running one, `followUp` waits for it to end. */
export type SendMode = Schemas["SendBody"]["mode"]

/** An image the user attaches to a message, its bytes base64-encoded. */
export type OutgoingImage = Schemas["OutgoingImage"]

/** A thread's factory workspace, null when it has none, and its preview. */
export type ThreadWorkspaceState = Schemas["ThreadWorkspaceState"]

/** The factory workspace a thread works in; `follow_up` is what the backend does next by itself. */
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
  /** The decided list changed: read it again. */
  | { type: "decided_changed" }

/** A secret an agent asked for, open until the user answers or declines it. */
export type OpenSecretRequest = Schemas["SecretRequest"]

const DEFAULT_THINKING = "medium"

/** `level` if `levels` offers it, else medium, else the highest offered; unchanged when `levels` is empty. */
export function clampThinking(level: string, levels: string[]): string {
  if (levels.length === 0 || levels.includes(level)) return level
  return levels.includes(DEFAULT_THINKING) ? DEFAULT_THINKING : levels[levels.length - 1]
}

/** `model` of `harness` at the level nearest to `thinking` (medium when null) it offers, null for a model without reasoning. */
export function modelRefFor(harness: Harness, model: Model, thinking: string | null): ModelRef {
  const levels = model.thinkingLevels
  return { harness: harness.id, model: model.id, thinking: levels.length === 0 ? null : clampThinking(thinking ?? DEFAULT_THINKING, levels) }
}

/** The id of Pi as gigachad runs it, loading only what the thread's role lists. */
export const PI_HARNESS = "pi-bare"

/** The model id a harness lists for its own pick, which names no model. */
export const INHERITED_MODEL = "default"

/** A harness's first model that names a model, else its first. */
export function firstNamedModel(harness: Harness): Model | undefined {
  return harness.models.find(({ id }) => id !== INHERITED_MODEL) ?? harness.models[0]
}

const BARE_HARNESS_SUFFIX = "-bare"

/** The harnesses a thread may start on or switch to: available, with models, and without a system prompt or tools of their own. */
export function selectableHarnesses(harnesses: Harness[]): Harness[] {
  return harnesses.filter((harness) => harness.id.endsWith(BARE_HARNESS_SUFFIX) && harness.available !== false && harness.models.length > 0)
}

/** The retired Claude harness: Pi serves its models under the provider `anthropic`. */
const RETIRED_CLAUDE_HARNESS = "claude-bare"
const CLAUDE_PROVIDER_ON_PI = "anthropic"

/**
 * A stored model choice as Pi serves it: one on the retired Claude harness becomes Pi's `anthropic/<slug>`, any other is unchanged.
 * Thinking the Pi model does not offer is dropped; null when Pi lists no such model.
 */
export function choiceOnServedHarness(choice: ModelRef, harnesses: Harness[]): ModelRef | null {
  if (choice.harness !== RETIRED_CLAUDE_HARNESS) return choice
  const piModelId = `${CLAUDE_PROVIDER_ON_PI}/${choice.model}`
  const piModel = harnesses.find(({ id }) => id === PI_HARNESS)?.models.find(({ id }) => id === piModelId)
  if (!piModel) return null
  const isThinkingOffered = choice.thinking !== null && piModel.thinkingLevels.includes(choice.thinking)
  return { harness: PI_HARNESS, model: piModel.id, thinking: isThinkingOffered ? choice.thinking : null }
}

/** The tool name of the part a `!` or `!!` run of a thread records. */
export const SHELL_UI_PART_TOOL = "shell"

/** A finished `!` or `!!` run; `context`: its output is for the agent too, `contextPending` until the next message took it along. */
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

/** The tool whose parts are widgets: HTML pages the agent shows the user. */
export const WIDGET_UI_PART_TOOL = "show_widget"
export const PREVIEW_UI_PART_TOOL = "show_preview"
export const PLOT_UI_PART_TOOL = "show_plot"

/** The name of the plot a part's content shows, null for any other content. */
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

export const TERMINAL_UI_PART_TOOL = "terminal"

/** How a background process ended. */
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

function processEnding(item: InjectedContextItem): string {
  const exit = item.processExit?.exit
  if (exit === undefined) return item.outcome === "success" ? "finished" : "failed"
  if (exit === "0") return "finished"
  if (exit === "lost") return "lost, no exit code"
  return `failed, exit code ${exit}`
}

// Must match the headings that `messagePools/agentText.ts` of harness-bridge writes
const POOL_MESSAGE_HEADING = /^(Message|Question|Answer) \S+ (?:to your question \S+ )?from (.+) in pool "[^"\n]*":\n\n/
const RETURNED_MESSAGE_HEADING = /^Returned \S+: your message \S+ never reached (.+) in pool "[^"\n]*"\. Its text:\n\n/

/** A message of another agent as people read it: its sender, and its Markdown without the ids; null for any other injection. */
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

/** The one line an injected context shows. */
export function injectedContextLabel(item: InjectedContextItem): string {
  if (item.source.kind === "process") return `${item.source.name} · ${processEnding(item)}`
  return poolMessageOf(item)?.label ?? item.summary
}

/** Pi's tool that runs a JavaScript script, whose tool calls are the call's nested calls. */
export const CODEMODE_TOOL = "codemode"

/** The script of a codemode call; null for any other call or arguments without a script. */
export function codemodeScriptOf(toolName: string, args: unknown): string | null {
  if (toolName !== CODEMODE_TOOL || !isRecord(args) || typeof args.code !== "string") return null
  return args.code
}

export type NestedCallState = "succeeded" | "failed" | "unfinished"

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

/** One line for the user on the factory's message about changes it merged into the thread's branch. */
export function branchSyncTitle(text: string): string {
  // Must match `syncMessage` and `conflictText` of agent-factory, only where they stand: the diff below may hold the same words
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
