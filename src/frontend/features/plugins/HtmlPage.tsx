// A plugin's `page.html` in the sandboxed frame, with the bridge that lets it call the plugin's actions.
// - In the page: `gigachad.call(action, input)` answers a promise, `gigachad.onChange(listener)` runs when the data changed
// - The frame has no access to the app (`HtmlFrame`): only these messages pass, and only to its own plugin's actions
"use client"

import { useEffect, useRef } from "react"
import { HtmlFrame } from "@/components/content/HtmlFrame"
import type { PluginHost } from "./hostApi"

const READY = "gigachad:plugin-ready"
const CALL = "gigachad:plugin-call"
const RESULT = "gigachad:plugin-result"
const CHANGED = "gigachad:plugin-changed"

const BRIDGE = `(() => {
  const calls = new Map(), listeners = new Set()
  let last = 0
  addEventListener("message", ({ source, data }) => {
    if (source !== parent || !data) return
    if (data.type === "${CHANGED}") listeners.forEach((listener) => listener())
    const call = data.type === "${RESULT}" && calls.get(data.id)
    if (!call) return
    calls.delete(data.id)
    if (data.error === undefined) call.resolve(data.result)
    else call.reject(new Error(data.error))
  })
  window.gigachad = {
    call: (action, input = {}) => new Promise((resolve, reject) => {
      calls.set(++last, { resolve, reject })
      parent.postMessage({ type: "${CALL}", id: last, action, input }, "*")
    }),
    onChange: (listener) => { listeners.add(listener); return () => listeners.delete(listener) },
  }
  parent.postMessage({ type: "${READY}" }, "*")
})()`

export function HtmlPage({ html, title, host, onChanged }: {
  html: string
  title: string
  host: PluginHost
  /** Subscribe to the plugin's data changes. */
  onChanged: (listener: () => void) => () => void
}) {
  const post = useRef<((message: unknown) => void) | null>(null)
  useEffect(() => onChanged(() => post.current?.({ type: CHANGED })), [onChanged])

  const answer = (data: unknown, reply: (message: unknown) => void) => {
    const message = data as { type?: unknown; id?: unknown; action?: unknown; input?: unknown } | null
    if (message?.type === READY) post.current = reply
    if (message?.type !== CALL) return
    host.callAction(String(message.action), (message.input ?? {}) as Record<string, unknown>).then(
      (result) => reply({ type: RESULT, id: message.id, result }),
      (cause: unknown) => reply({ type: RESULT, id: message.id, error: cause instanceof Error ? cause.message : String(cause) }),
    )
  }
  return <div className="flex h-full flex-col"><HtmlFrame html={html} title={title} isFilling bridge={{ script: BRIDGE, onMessage: answer }} /></div>
}
