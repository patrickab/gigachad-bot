/**
 * Pi shapes the Pi tab reads: custom messages, commands, models and extension dialogs (pi docs `rpc.md`, `message-types.md`).
 *
 * - Subset only: unknown fields are tolerated and ignored
 */

import type { ImageContent, TextContent } from "@/features/conversation/tools/types"

// The tool call shapes are shared with the chat's tool rows
export type { ImageContent, TextContent, ToolCall, ToolRun } from "@/features/conversation/tools/types"

/** `details` is the sending extension's own data for its renderer, never sent to the model. */
export interface CustomMessage { role: "custom"; customType: string; content: string | (TextContent | ImageContent)[]; display: boolean; details?: unknown; timestamp: number }

/** `get_commands` row: extension command, prompt template or skill (`skill:<name>`). */
export interface PiCommand { name: string; description?: string; source: "extension" | "prompt" | "skill" }

export interface PiModel { id: string; name?: string; provider: string; reasoning?: boolean }

/** An `extension_ui_request` dialog that blocks pi until answered (`select`, `confirm`, `input`, `editor`). */
export type ExtensionDialog =
  | { id: string; method: "select"; title: string; options: string[] }
  | { id: string; method: "confirm"; title: string; message?: string }
  | { id: string; method: "input"; title: string; placeholder?: string }
  | { id: string; method: "editor"; title: string; prefill?: string }
