// Counts the messages the data layer receives, as one `browser.socket` record per minute, type and cause
// (contract browser-records).
// - Runs for every message, also each small one of a streaming answer: nothing is parsed, only the start of a message is matched
// - A type is an event name or the leading `type` field, and only if it looks like a name: no other content enters a record
// - Never loads the data layer: `lib/clientSetup.ts` hands `countStreamMessage` to it before it is set up
import { addPageRecord } from "./records"
import { isRecording } from "./recording"
import { currentCause, type Cause } from "./requestHeaders"

interface Traffic {
  type: string
  cause: Cause
  count: number
  bytes: number
}

const WINDOW_MS = 60_000
const LEADING_TYPE = /^\{\s*"type"\s*:\s*"([^"\\]{1,64})"/
/** The pattern of a record's name, which the backend checks. */
const TYPE_NAME = /^[A-Za-z][A-Za-z0-9_.-]{0,63}$/

const trafficByKey = new Map<string, Traffic>()
let windowTimer: ReturnType<typeof setTimeout> | undefined

function messageType(data: string | ArrayBuffer, eventName: string | undefined): string {
  if (eventName === undefined && typeof data !== "string") return "binary"
  const type = eventName ?? LEADING_TYPE.exec(data as string)?.[1]
  return type !== undefined && TYPE_NAME.test(type) ? type : "other"
}

/** Counted in place: encoding a message only to measure it would copy every one. */
function utf8Length(text: string): number {
  let byteCount = text.length
  for (let index = 0; index < text.length; index++) {
    const code = text.charCodeAt(index)
    if (code < 0x80) continue
    // Each half of a surrogate pair stands for two of its four bytes
    const isTwoBytes = code < 0x800 || (code >= 0xd800 && code <= 0xdfff)
    byteCount += isTwoBytes ? 1 : 2
  }
  return byteCount
}

function recordTraffic(): void {
  clearTimeout(windowTimer)
  windowTimer = undefined
  for (const { type, cause, count, bytes } of trafficByKey.values()) {
    addPageRecord({ area: "browser.socket", name: type, count, bytes, detail: { cause } })
  }
  trafficByKey.clear()
}

function startWindow(): void {
  windowTimer = setTimeout(recordTraffic, WINDOW_MS)
  // A hidden page can be at its end. Capturing runs before the sending's listeners, so these counts still leave with it
  document.addEventListener("visibilitychange", recordTraffic, true)
  window.addEventListener("pagehide", recordTraffic, true)
}

/** Count one received message; `eventName`: the event's name where the transport has one. */
export function countStreamMessage(data: string | ArrayBuffer, eventName?: string): void {
  if (!isRecording()) return
  if (windowTimer === undefined) startWindow()
  const type = messageType(data, eventName)
  const cause = currentCause()
  const key = `${type} ${cause}`
  let traffic = trafficByKey.get(key)
  if (!traffic) trafficByKey.set(key, traffic = { type, cause, count: 0, bytes: 0 })
  traffic.count += 1
  traffic.bytes += typeof data === "string" ? utf8Length(data) : data.byteLength
}
