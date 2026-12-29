// Shows an untrusted HTML document in a frame that cannot reach the app, filling its place in a flex column.
// Its scripts run and it may load scripts, styles and images from https; it cannot fetch, open windows or submit forms.
"use client"

import { useEffectEvent, useLayoutEffect, useMemo, useRef } from "react"

export const HTML_FRAME_ERROR_MESSAGE = "gigachad:html-frame-error"

// Security boundary: requests from the frame are same-site to the app and would carry its cookies
const CONTENT_SECURITY_POLICY = [
  "default-src https: data: blob: 'unsafe-inline' 'unsafe-eval'",
  "connect-src 'none'",
  "form-action 'none'",
].join("; ")

const ERROR_REPORTER = `(() => {
  const report = (message) => parent.postMessage({ type: ${JSON.stringify(HTML_FRAME_ERROR_MESSAGE)}, message: String(message) }, "*")
  addEventListener("error", (event) => {
    if (event.message) report(event.message + (event.lineno ? " (line " + event.lineno + ")" : ""))
  })
  addEventListener("unhandledrejection", (event) => report(event.reason))
})()`

const FRAME_PREAMBLE =
  `<meta http-equiv="Content-Security-Policy" content="${CONTENT_SECURITY_POLICY}">` +
  `<script>${ERROR_REPORTER}</script>`

const DOCTYPE = /^\s*<!doctype[^>]*>/i

interface HtmlFrameProps {
  html: string
  /** Accessible name of the frame, e.g. the tool's name. */
  title: string
  /** A script run ahead of the document's own, and the handler of every message the frame posts; `reply` posts back into the frame. */
  bridge?: { script: string; onMessage: (data: unknown, reply: (message: unknown) => void) => void }
  /** Called with each uncaught script error; its text comes from the untrusted document. */
  onScriptError?: (message: string) => void
}

/** The document with the content policy, the error reporter and `script` ahead of its own markup. */
export function withFramePreamble(html: string, script?: string): string {
  // Anything before the doctype would switch the page to quirks mode
  const doctype = html.match(DOCTYPE)?.[0] ?? ""
  return doctype + FRAME_PREAMBLE + (script ? `<script>${script}</script>` : "") + html.slice(doctype.length)
}

function readScriptError(data: unknown): string | null {
  if (typeof data !== "object" || data === null) return null
  const { type, message } = data as { type?: unknown; message?: unknown }
  return type === HTML_FRAME_ERROR_MESSAGE && typeof message === "string" ? message : null
}

export function HtmlFrame({ html, title, bridge, onScriptError }: HtmlFrameProps) {
  const frameRef = useRef<HTMLIFrameElement>(null)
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
      // Security boundary: with `allow-same-origin` the document could read the app's cookies, storage and page
      sandbox="allow-scripts"
      referrerPolicy="no-referrer"
      srcDoc={frameDocument}
      // A page without a background of its own expects a browser tab's white below its black text
      style={{ display: "block", width: "100%", flex: "1 1 0", minHeight: 0, border: 0, background: "white" }}
    />
  )
}
