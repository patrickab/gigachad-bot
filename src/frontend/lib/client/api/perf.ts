// The route that stores what the page measured about itself (contract browser-records); `lib/perf` fills and sends the records.
// - The backend refuses the whole body with 422 when one name or value breaks the contract's patterns or limits: numbers are
//   finite and not negative, `count` is at least 1, `bytes` and `count` are whole, and what is unknown is left out
import { post } from "../http/request"

export type PageRecordArea = "browser.interaction" | "browser.long_frame" | "browser.frames" | "browser.slow_input"
  | "browser.memory" | "browser.socket"

export interface PageRecord {
  /** How long before the sending the event ended. */
  age_ms: number
  area: PageRecordArea
  name: string
  ms?: number
  bytes?: number
  count?: number
  trace?: string
  detail?: Record<string, number | boolean | string>
}

/** Store 1 to 200 `records`; `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB. */
export async function sendPageRecords(records: PageRecord[], isAgent: boolean, { keepalive = false } = {}): Promise<void> {
  await post("/perf/records", { is_agent: isAgent, records }, { keepalive })
}
