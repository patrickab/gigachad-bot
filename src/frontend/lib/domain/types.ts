// Shared types: chat messages, tool calls, model catalogs and what a Pi tab shows.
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

/** A cited source, without the evidence text that only the model sees. */
export interface ToolSource {
  label?: string
  title: string
  url: string
}

/** Plotly figure JSON as `fig.to_json()` writes it. */
export interface PlotFigure {
  data?: unknown[]
  layout?: Record<string, unknown>
  frames?: unknown[]
}

/** Any JSON object passes: Plotly validates the interior. */
export function isPlotFigure(value: unknown): value is PlotFigure {
  return isRecord(value)
}

/** The detail of whichever tool ran. Saved chats may carry keys that are no longer written. */
interface ToolCallDetail {
  /** The text a tool without a result view of its own answered with. */
  text?: string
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

/** `tool_progress` SSE payload: the updated stages of a running tool. */
export interface ToolCallProgress {
  id: string
  stages: ToolStage[]
}

/** `tool_call` SSE payload: the call the model made, before it runs. */
export interface ToolCallStarted {
  id: string
  name: string
  arguments: Record<string, unknown>
}

/** `tool_result` SSE payload; it carries no arguments or status. */
export interface ToolCallResult {
  id: string
  name: string
  /** Short result headline, e.g. "8 sources". */
  summary: string
  sources: ToolSource[]
  detail: ToolCallDetail
  error: string | null
}

/** A tool call the model made mid-answer. It belongs to that assistant message and is no pair of its own. */
export interface ToolCallRecord {
  id: string
  name: string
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

/** The request of `POST /api/chat`. The server ignores tools it does not offer; no `tools` means a tool-free completion. */
export type ChatRequest = Omit<ChatRequestWire, BackendDefaultedField | "messages" | "tools" | "tool_options">
  & Partial<Pick<ChatRequestWire, BackendDefaultedField>>
  & { messages?: { role: string; content: string }[]; tools?: string[]; tool_options?: Partial<Schemas["ToolOptions"]> }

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
 * What a Pi tab shows: an agent thread in `repo` (an absolute folder, or a checkout name under `~/git`), `threadId` null
 * until its first message creates one.
 */
export type PiView =
  | { threadId: string | null; repo: string; sessionId?: undefined }
  // A stored tab from before agent threads, until its session is imported as one
  | { sessionId: string; repo: string; threadId?: undefined }

