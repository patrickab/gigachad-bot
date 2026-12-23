/* Registers the `text/html` tool output renderer: output that is a full HTML document, or that holds ```html fences,
   shows that HTML in the sandboxed HtmlFrame; text around a fence stays text.
   - Only a document that starts with a doctype or `<html>`, or an explicit ```html fence, counts as HTML: a diff of an
     .html file or a log line with `<div>` stays text (falls through to `next()`)
   - Registered as a side effect of importing this module (see renderers.ts). */
"use client"

import type { ReactNode } from "react"
import { HtmlFrame } from "@/components/content/HtmlFrame"
import { registerOutputRenderer } from "./renderers"

export const HTML_OUTPUT_KIND = "text/html"

const FRAME_TITLE = "HTML output"
const FULL_DOCUMENT = /^\s*(<!doctype\s+html[\s>]|<html[\s>])/i
const HTML_FENCE = /^```html[^\S\n]*\n([\s\S]*?)\n?^```[^\S\n]*$/gim

type OutputPart = { kind: "text"; text: string } | { kind: "html"; html: string }

/** Split `content` at its ```html fences into text and HTML parts, dropping blank text between them. */
function splitHtmlFences(content: string): OutputPart[] {
  const parts: OutputPart[] = []
  const pushText = (text: string) => {
    if (text.trim() !== "") parts.push({ kind: "text", text: text.replace(/^\n+|\n+$/g, "") })
  }
  let textStart = 0
  for (const fence of content.matchAll(HTML_FENCE)) {
    pushText(content.slice(textStart, fence.index))
    parts.push({ kind: "html", html: fence[1] })
    textStart = fence.index + fence[0].length
  }
  pushText(content.slice(textStart))
  return parts
}

/** The `text/html` output renderer: a frame for a full document, frames and text for fenced HTML, else `next()`. */
export function renderHtmlOutput(content: string, next: () => ReactNode): ReactNode {
  if (FULL_DOCUMENT.test(content)) return <HtmlFrame html={content.trim()} title={FRAME_TITLE} />
  const parts = splitHtmlFences(content)
  const hasHtmlFence = parts.some((part) => part.kind === "html")
  if (!hasHtmlFence) return next()
  return parts.map((part, index) =>
    part.kind === "html" ? (
      <HtmlFrame key={index} html={part.html} title={FRAME_TITLE} />
    ) : (
      <pre key={index} className="pi-tool-call-output-text">{part.text}</pre>
    ),
  )
}

registerOutputRenderer(HTML_OUTPUT_KIND, renderHtmlOutput)
