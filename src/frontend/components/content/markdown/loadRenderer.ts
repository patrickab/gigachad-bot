// Loads what `LaTeXMarkdown` draws with (`MarkdownRenderer.tsx`) and names the props both take.
// - `LaTeXMarkdown` loads it when it first shows; `loadMarkdownRenderer` starts it early, where markdown is on its way
// - The renderer's module hands itself over as it runs, so a page that imports it statically has it from the start
import type { ComponentType, CSSProperties } from "react"

/** Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. */
export interface FileLinks {
  base: string
  /** Opens `path`, at 1-based `line` where the opener can (a finding's `file:line`). */
  open: (path: string, line?: number) => void
}

export interface MarkdownProps {
  content: string
  /** Text still arriving: rendered block by block, not editable yet. */
  streaming?: boolean
  /** Tighter spacing for dense surfaces, without outline and block editing. */
  compact?: boolean
  /** Makes checkboxes, tables and blocks editable: receives the whole markdown with the edit applied. Unset: read-only. */
  onContentChange?: (newContent: string) => void
  /** Hands an open block to `onContentChange` while it is typed, for a file others follow (Neovim); else once it is left. */
  savesWhileTyping?: boolean
  style?: CSSProperties
  /** Free space around the text in px, seen as the same on every side. The host's scroller then needs none: a longer text runs to its edge. */
  padding?: number
  /** Host folder relative image paths resolve against, the document's own. Without it they stay blocked. */
  imageDirectory?: string
  /** Opens local file links and inline-code paths in the shell instead of navigating. */
  fileLinks?: FileLinks
  /** Shows an outline beside a text with several headings; needs a free margin at its right. */
  outline?: boolean
}

/** The root's `style` with `padding`. Above and below, the space a line of text has over its letters is taken off, so all sides look alike. */
export function paddedStyle(style: CSSProperties | undefined, padding: number | undefined): CSSProperties | undefined {
  if (!padding) return style
  // markdown.css places the block editor and the gutter by the variable
  return { ...style, padding: `max(0px, ${padding}px - 0.4em) ${padding}px`, "--markdown-padding": `${padding}px` } as CSSProperties
}

let renderer: ComponentType<MarkdownProps> | null = null
let loading: Promise<unknown> | null = null
const listeners = new Set<() => void>()

/** The renderer's module hands itself over here once it runs. */
export function provideMarkdownRenderer(component: ComponentType<MarkdownProps>): void {
  renderer = component
  for (const listener of listeners) listener()
}

/** Load the renderer unless it is there; a load that failed is tried again by the next call. */
export function loadMarkdownRenderer(): void {
  if (renderer) return
  loading ??= import("@/components/content/markdown/MarkdownRenderer").catch(() => { loading = null })
}

export function subscribeMarkdownRenderer(listener: () => void): () => void {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

export const currentMarkdownRenderer = () => renderer
