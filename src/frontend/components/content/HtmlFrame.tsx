/* Shows an untrusted HTML document from an agent's tool inline in a tool row.
   - Isolation: `sandbox="allow-scripts"` only, so the document runs in an opaque origin: no same-origin access to the
     app (cookies, storage, DOM), no top navigation, no popups, no form submission
   - An injected CSP blocks fetch, XHR and WebSocket (`connect-src 'none'`) and form posts, since requests from the
     frame are still same-site to the app and would carry its cookies; scripts, styles and images may load from https
   - Height: the parent cannot read an opaque frame's DOM, so an injected script reports the document's height by
     `postMessage` ({ type: HTML_FRAME_HEIGHT_MESSAGE, height }) on every resize; only messages whose source is this
     frame's window are accepted, and the height is capped at `maxHeightPx` (the document scrolls inside beyond it)
   - Script errors: a second injected script posts uncaught errors and rejections ({ type: HTML_FRAME_ERROR_MESSAGE,
     message }) for `onScriptError`; the text comes from the untrusted page
   - Transparent inline: the app sets no `color-scheme`, so the frame paints no backdrop where the document sets no
     background. A filling frame is a page of its own: white like a browser tab, or its default black text would be unreadable
   - `bridge`: a script of the app that runs before the page, and what answers the messages it posts (a plugin's page calling its actions)
   Used by the tool output renderers, the widgets, the file preview of the panel and plugin pages. */
"use client"

import { useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from "react"

export const HTML_FRAME_HEIGHT_MESSAGE = "gigachad:html-frame-height"
export const HTML_FRAME_ERROR_MESSAGE = "gigachad:html-frame-error"

const DEFAULT_MAX_HEIGHT_PX = 480
const INITIAL_HEIGHT_PX = 0

const CONTENT_SECURITY_POLICY = [
  "default-src https: data: blob: 'unsafe-inline' 'unsafe-eval'",
  "connect-src 'none'",
  "form-action 'none'",
].join("; ")

const HEIGHT_REPORTER = `(() => {
  const root = document.documentElement
  let reportedHeight = -1
  const report = () => {
    const height = Math.ceil(root.getBoundingClientRect().height)
    if (height === reportedHeight) return
    reportedHeight = height
    parent.postMessage({ type: ${JSON.stringify(HTML_FRAME_HEIGHT_MESSAGE)}, height }, "*")
  }
  const observer = new ResizeObserver(report)
  observer.observe(root)
  document.addEventListener("DOMContentLoaded", () => { if (document.body) observer.observe(document.body); report() })
  addEventListener("load", report)
})()`

const ERROR_REPORTER = `(() => {
  const report = (message) => parent.postMessage({ type: ${JSON.stringify(HTML_FRAME_ERROR_MESSAGE)}, message: String(message) }, "*")
  addEventListener("error", (event) => {
    if (event.message) report(event.message + (event.lineno ? " (line " + event.lineno + ")" : ""))
  })
  addEventListener("unhandledrejection", (event) => report(event.reason))
})()`

const FRAME_PREAMBLE =
  `<meta http-equiv="Content-Security-Policy" content="${CONTENT_SECURITY_POLICY}">` +
  `<script>${HEIGHT_REPORTER}</script><script>${ERROR_REPORTER}</script>`

const DOCTYPE = /^\s*<!doctype[^>]*>/i

interface HtmlFrameProps {
  /** The untrusted HTML document to show. */
  html: string
  /** Accessible name of the frame, e.g. the tool's name. */
  title: string
  /** Height beyond which the document scrolls inside the frame. */
  maxHeightPx?: number
  /** Take the height of the flex column it sits in instead of the document's. */
  isFilling?: boolean
  /** A script run ahead of the document's own, and the handler of every message the frame posts; `reply` posts back into the frame. */
  bridge?: { script: string; onMessage: (data: unknown, reply: (message: unknown) => void) => void }
  /** Called with each uncaught script error of the document. */
  onScriptError?: (message: string) => void
}

/** Put the CSP, the height reporter and `script` ahead of the document's own markup, after its doctype (keeps standards mode). */
export function withFramePreamble(html: string, script?: string): string {
  const doctype = html.match(DOCTYPE)?.[0] ?? ""
  return doctype + FRAME_PREAMBLE + (script ? `<script>${script}</script>` : "") + html.slice(doctype.length)
}

function readReportedHeight(data: unknown): number | null {
  if (typeof data !== "object" || data === null) return null
  const message = data as { type?: unknown; height?: unknown }
  const isHeightMessage = message.type === HTML_FRAME_HEIGHT_MESSAGE
  const isValidHeight = typeof message.height === "number" && Number.isFinite(message.height) && message.height >= 0
  return isHeightMessage && isValidHeight ? (message.height as number) : null
}

function readScriptError(data: unknown): string | null {
  if (typeof data !== "object" || data === null) return null
  const { type, message } = data as { type?: unknown; message?: unknown }
  return type === HTML_FRAME_ERROR_MESSAGE && typeof message === "string" ? message : null
}

export function HtmlFrame({ html, title, maxHeightPx = DEFAULT_MAX_HEIGHT_PX, isFilling = false, bridge, onScriptError }: HtmlFrameProps) {
  const frameRef = useRef<HTMLIFrameElement>(null)
  const [contentHeightPx, setContentHeightPx] = useState(INITIAL_HEIGHT_PX)
  const bridgeScript = bridge?.script
  const frameDocument = useMemo(() => withFramePreamble(html, bridgeScript), [html, bridgeScript])

  const scriptFailed = useEffectEvent((message: string) => onScriptError?.(message))
  // An opaque origin has no name to address: the message reaches this frame's window only
  const bridged = useEffectEvent((data: unknown) => bridge?.onMessage(data, (message) => frameRef.current?.contentWindow?.postMessage(message, "*")))

  // Before the frame can run: a passive effect may come after its first message, which would be lost
  useLayoutEffect(() => {
    const onMessage = (event: MessageEvent) => {
      const isFromThisFrame = event.source !== null && event.source === frameRef.current?.contentWindow
      if (!isFromThisFrame) return
      const height = readReportedHeight(event.data)
      if (height !== null) setContentHeightPx(height)
      const scriptError = readScriptError(event.data)
      if (scriptError !== null) scriptFailed(scriptError)
      bridged(event.data)
    }
    window.addEventListener("message", onMessage)
    return () => window.removeEventListener("message", onMessage)
  }, [])

  return (
    <iframe
      ref={frameRef}
      title={title}
      sandbox="allow-scripts"
      referrerPolicy="no-referrer"
      srcDoc={frameDocument}
      style={{
        display: "block",
        width: "100%",
        ...(isFilling ? { flex: "1 1 0", minHeight: 0 } : { height: Math.min(contentHeightPx, maxHeightPx) }),
        border: 0,
        background: isFilling ? "white" : "transparent",
      }}
    />
  )
}
