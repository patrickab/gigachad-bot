// The app's markdown component: every surface renders markdown through it.
// - Draws with `markdown/MarkdownRenderer.tsx`, about a quarter of the desktop's start code, which loads on first use
// - Until it is there the source shows as plain text
// - A page whose content is markdown (the phone's) imports the renderer itself and never shows the plain text
"use client"

import { memo, useEffect, useSyncExternalStore } from "react"
import { currentMarkdownRenderer, loadMarkdownRenderer, paddedStyle, subscribeMarkdownRenderer, type MarkdownProps } from "@/components/content/markdown/loadRenderer"

export type { FileLinks } from "@/components/content/markdown/loadRenderer"

/** Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. */
export const LaTeXMarkdown = memo(function LaTeXMarkdown(props: MarkdownProps) {
  const Renderer = useSyncExternalStore(subscribeMarkdownRenderer, currentMarkdownRenderer, currentMarkdownRenderer)
  useEffect(loadMarkdownRenderer, [])
  if (Renderer) return <Renderer {...props} />
  return <div className="whitespace-pre-wrap break-words" style={paddedStyle(props.style, props.padding)}>{props.content}</div>
})
