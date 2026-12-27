// Sends the buffered records to the backend (contract browser-records).
// - About every 30 s while there are some, once the page is idle and no interaction runs: sending must not slow what is measured
// - At once when the page gets hidden, which can be its end; that also drops the running interactions
// - A failed sending is dropped: records are worth no retry, and none may disturb the page
import { sendPageRecords, type PageRecord } from "@/lib/client"
import { cancelAllInteractions, isInteractionRunning } from "./interactions"
import { hasRecords, listenForRecords, takeRecords } from "./records"
import { isAgentBrowser } from "./requestHeaders"

const SEND_INTERVAL_MS = 30_000
const MAX_BATCH_RECORDS = 200
/** The browser keeps at most 64 KiB alive in all; the rest is left for what wraps the records. */
const MAX_KEEPALIVE_BYTES = 60 * 1024

let isSendingPlanned = false

/** Send records from now on. */
export function startSending(): void {
  listenForRecords(planSending)
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) sendAtPageEnd()
  })
  // Safari closes a page without the event above
  window.addEventListener("pagehide", sendAtPageEnd)
}

function planSending(): void {
  if (isSendingPlanned) return
  isSendingPlanned = true
  setTimeout(() => whenIdle(sendIfQuiet), SEND_INTERVAL_MS)
}

/** Safari has no idle callback: there the timer alone has to do. */
export function whenIdle(callback: () => void): void {
  if (typeof requestIdleCallback === "function") requestIdleCallback(callback)
  else callback()
}

function sendIfQuiet(): void {
  isSendingPlanned = false
  if (!hasRecords()) return
  if (isInteractionRunning()) planSending()
  else sendBuffered()
}

function sendAtPageEnd(): void {
  cancelAllInteractions()
  sendBuffered({ isPageEnding: true })
}

function sendBuffered({ isPageEnding = false } = {}): void {
  let records = takeRecords()
  // Only the first batch can be kept alive: a further one arrives only if the page lives on
  let keepalive = isPageEnding
  while (records.length > 0) {
    const length = keepalive ? keepaliveBatchLength(records) : MAX_BATCH_RECORDS
    void sendBatch(records.slice(0, length), keepalive)
    records = records.slice(length)
    keepalive = false
  }
}

/** How many of `records`, from the first, fit into one request that outlives the page. Their texts are ASCII: a character is a byte. */
function keepaliveBatchLength(records: PageRecord[]): number {
  let bytes = 0
  const firstTooMany = records.slice(0, MAX_BATCH_RECORDS).findIndex((record) => {
    bytes += JSON.stringify(record).length + 1
    return bytes > MAX_KEEPALIVE_BYTES
  })
  return firstTooMany === -1 ? MAX_BATCH_RECORDS : firstTooMany
}

async function sendBatch(records: PageRecord[], keepalive: boolean): Promise<void> {
  try {
    await sendPageRecords(records, isAgentBrowser(), { keepalive })
  } catch {
    // Dropped on purpose, see the header
  }
}
