// The frontend's shared domain types: chat usage and messages, model catalogs, workspace views (Pi) and the shapes the
// backend's non-thread routes answer. Agent-thread wire shapes live in `./threads.ts`, not here.
// - A shape the backend's schema declares is an alias of the generated type (narrowed only where noted); the rest (saved
//   messages, tool-call records, SSE payloads) has no schema and stays hand-written
// - `PiView` is a union: a thread view (`threadId`, null before the first send) or a legacy pre-thread Pi session (`sessionId`);
//   tabs persisted before the switch still carry the legacy form until their session is imported
import type { components } from "@/lib/client/generated/openapi"
import { isRecord } from "@/lib/utils"

type Schemas = components["schemas"]

// `Usage` and `Message` are type aliases, not interfaces: only those fit the schema's loose dicts of a saved chat
export type Usage = {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
}

export interface Attachment {
  name: string
  mime: string
  url: string
  /** Smaller preview of an image (`url` is the full one), shown in the message tiles. */
  thumbUrl?: string
  content?: string
  parsedMd?: string
  /** The PDF has no `parsedMd` because its extraction failed. True only as of the attach call that answered it. */
  extractionFailed?: boolean
  /** What the user can do about a failed extraction, when its cause is not the PDF. */
  extractionAdvice?: string | null
  /** A PDF the user chose not to extract: it is never parsed and the model gets no text of it. */
  noExtract?: boolean
  active: boolean
  /** Live reference to its source document (mount path or app document key): no upload copy exists, it is re-read on every send. */
  vaultPath?: string
  /** The reference's source could not be found on the last send, the content is the last known one. */
  missing?: boolean
}

/** The tools this build can actually offer the model. */
export type ToolName = "web_search" | "web_fetch" | "show_plot"

/** A name read back from a saved chat. Widened past `ToolName` so old chats still render,
 *  while only `ToolName` may be sent as an offered tool. */
type ToolCallName = ToolName | (string & {})

/** A cited source as it reaches the browser: the backend strips the model-only evidence
 *  `content` from every source before emitting the result event. */
export interface ToolSource {
  label?: string
  title: string
  url: string
}

/** Plotly figure JSON exactly as `fig.to_json()` writes it; Plotly validates the interior. */
export interface PlotFigure {
  data?: unknown[]
  layout?: Record<string, unknown>
  frames?: unknown[]
}

/** Any JSON object passes: Plotly validates the interior, so the guard only rejects non-objects. */
export function isPlotFigure(value: unknown): value is PlotFigure {
  return isRecord(value)
}

/** Per-tool detail, flattened: one record holds whichever tool ran, and saved chats may carry
 *  keys this build no longer writes. */
interface ToolCallDetail {
  costs?: number
  /** Storage key of the plot's figure; chats saved before it hold the `figure` itself. */
  figureAsset?: string
  figure?: PlotFigure
  /** Storage key of a plot draft's image, null when none could be drawn; `draft` is its number. */
  imageAsset?: string | null
  draft?: number
  title?: string
  /** The model that drew the plot cannot see images, so it never looked at it. */
  isUnseen?: boolean
  brief?: string
  script?: string
  mermaid?: string
  mindmap?: string
  [key: string]: unknown
}

interface ToolStage {
  id: string
  label: string
  status: "running" | "done" | "error"
  started_at: number
  duration: number
}

/** `tool_progress` SSE payload: an updated timeline for a running tool. */
export interface ToolCallProgress {
  id: string
  stages: ToolStage[]
}

/** `tool_call` SSE payload: the call the model made, before it runs. */
export interface ToolCallStarted {
  id: string
  name: ToolName
  arguments: Record<string, unknown>
}

/** `tool_result` SSE payload: every field is always present on the wire. It carries no
 *  arguments or status, so the browser keeps the arguments it already has and derives status. */
export interface ToolCallResult {
  id: string
  name: ToolName
  /** Short result headline, e.g. "8 sources". */
  summary: string
  sources: ToolSource[]
  detail: ToolCallDetail
  error: string | null
}

/** A tool invocation the model made on its own, rendered as its own chat element.
 *  Unlike a QA pair it has no user turn: it is produced mid-answer and belongs to the
 *  assistant message it interrupted, so pair indexing and branching stay untouched. */
export interface ToolCallRecord {
  id: string
  name: ToolCallName
  arguments: Record<string, unknown>
  status: "running" | "done" | "error"
  summary?: string
  sources?: ToolSource[]
  detail?: ToolCallDetail
  error?: string | null
  /** Outputs of the retired workspace agent, in older chats only. */
  sandbox?: SandboxToolResultRecord | null
  stages?: ToolStage[]
}

interface SandboxAssetRef {
  sha256: string
  media_type: string
  size_bytes: number
  asset_path: string
}

export interface SandboxOutputRecord {
  display_id: string | null
  title: string | null
  mime_bundle: Record<string, SandboxAssetRef>
  text: string | null
}

export interface SandboxToolResultRecord {
  status: "completed" | "failed" | "cancelled"
  manifest_id: string | null
  workspace_changed: boolean
  outputs: SandboxOutputRecord[]
}

export type Message = {
  role: "user" | "assistant" | "system" | "tool"
  content: string
  attachments?: Attachment[]
  hiddenContent?: string
  tool_call_id?: string
  tool_calls?: ToolCallRecord[]
}

type ChatRequestWire = Schemas["ChatRequest"]
type BackendDefaultedField = "system_prompt" | "downscale_images" | "draws_diagrams"

/**
 * The chat stream's request (`POST /api/chat`). Narrowed from the schema: fields the backend defaults stay optional, prior
 * messages are role and content pairs, and only `ToolName`s may be offered; empty or absent `tools` means a tool-free completion.
 */
export type ChatRequest = Omit<ChatRequestWire, BackendDefaultedField | "messages" | "tools" | "tool_options">
  & Partial<Pick<ChatRequestWire, BackendDefaultedField>>
  & { messages?: { role: string; content: string }[]; tools?: ToolName[]; tool_options?: Partial<Schemas["ToolOptions"]> }

export type ModelsResponse = Schemas["ModelsResponse"]

/** Ordered `reasoning_effort` values the model accepts, `none` = off, empty = can't reason. */
export type ReasoningLevels = Schemas["ReasoningLevels"]

export type ModelDefaults = Schemas["ModelDefaults"]

export type ModelProvider = Schemas["ModelProvider"]

export type PiCatalog = Schemas["PiCatalog"]

export type BackendConfig = Schemas["BackendConfig"]

export type ProviderUsageReport = Schemas["ProviderUsageReport"]

export type PromptMeta = Schemas["PromptMeta"]

/**
 * What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null until its
 * first message creates one. Legacy: a tab naming a Pi session from before agent threads (`sessionId`), read only until that
 * session is imported as a thread.
 */
export type PiView =
  | { threadId: string | null; repo: string; sessionId?: undefined }
  | { sessionId: string; repo: string; threadId?: undefined }

