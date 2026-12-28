// The bounded buffer of the page's performance records, which wait here to be sent.
// Import only types of the data layer: this file runs before that is set up.
import type { PageRecord } from "@/lib/client"
import { isRecording } from "./recording"
import { viewDetail } from "./view"

export type RecordContent = Omit<PageRecord, "age_ms">

interface BufferedRecord {
  /** When the event ended, on the clock of `performance.now()`. */
  endedAt: number
  /** Called when the record leaves: the browser reports an event's requests late. */
  build: () => RecordContent
}

const MAX_BUFFERED_RECORDS = 1_000
/** The backend refuses an older record, and with it the batch. */
const MAX_AGE_MS = 24 * 60 * 60 * 1_000

const buffer: BufferedRecord[] = []
let onRecordAdded = () => {}

/** Call `listener` for every record added from now on, in place of a former listener. */
export function listenForRecords(listener: () => void): void {
  onRecordAdded = listener
}

export function hasRecords(): boolean {
  return buffer.length > 0
}

/**
 * Add a record of an event that ended now; its detail gets what is in front now, where it does not say so itself.
 * Leave out a value that may break the backend's patterns: it refuses the whole batch for one.
 */
export function addPageRecord(record: RecordContent): void {
  if (!isRecording()) return
  const content = { ...record, detail: { ...viewDetail(), ...record.detail } }
  bufferRecord({ endedAt: performance.now(), build: () => content })
}

/** Add a record; a full buffer drops its oldest one. */
export function bufferRecord(record: BufferedRecord): void {
  if (buffer.length === MAX_BUFFERED_RECORDS) buffer.shift()
  buffer.push(record)
  onRecordAdded()
}

/** Empty the buffer, without the records too old for the backend. */
export function takeRecords(): PageRecord[] {
  const now = performance.now()
  return buffer.splice(0)
    .filter(({ endedAt }) => now - endedAt <= MAX_AGE_MS)
    .map(({ endedAt, build }) => ({ age_ms: Math.round(now - endedAt), ...build() }))
}
