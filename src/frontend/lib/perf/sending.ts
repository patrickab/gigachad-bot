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
  const records = takeRecords()
  for (let start = 0; start < records.length; start += MAX_BATCH_RECORDS) {
    // The browser keeps at most 64 KiB alive in all, about one batch: a further one arrives only if the page lives on
    const keepalive = isPageEnding && start === 0
    void sendBatch(records.slice(start, start + MAX_BATCH_RECORDS), keepalive)
  }
}

async function sendBatch(records: PageRecord[], keepalive: boolean): Promise<void> {
  try {
    await sendPageRecords(records, isAgentBrowser(), { keepalive })
  } catch {
    // Dropped on purpose, see the header
  }
}
