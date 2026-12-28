/** The subset of Pi's shapes the app reads: custom messages, commands, models and extension dialogs. */

import type { ImageContent, TextContent } from "@/features/conversation/tools/types"

export type { ImageContent, TextContent, ToolCall, ToolRun } from "@/features/conversation/tools/types"

/** `details` is the sending extension's own data for its renderer, never sent to the model. */
export interface CustomMessage { role: "custom"; customType: string; content: string | (TextContent | ImageContent)[]; display: boolean; details?: unknown; timestamp: number }

/** A skill is named `skill:<name>`. */
export interface PiCommand { name: string; description?: string; source: "extension" | "prompt" | "skill" }

export interface PiModel { id: string; name?: string; provider: string; reasoning?: boolean }

/** An extension's dialog, which blocks Pi until answered. */
export type ExtensionDialog =
  | { id: string; method: "select"; title: string; options: string[] }
  | { id: string; method: "confirm"; title: string; message?: string }
  | { id: string; method: "input"; title: string; placeholder?: string }
  | { id: string; method: "editor"; title: string; prefill?: string }
