// The call that stores what the page measured about itself.
import { post } from "../http/request"

export type PageRecordArea = "browser.interaction" | "browser.long_frame" | "browser.frames" | "browser.slow_input"
  | "browser.memory" | "browser.socket"

/** One measurement: numbers are finite and not negative, `bytes` and `count` whole, `count` at least 1; what is unknown is left out. */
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

/** Store 1 to 200 `records`, all refused when one is invalid. `isAgent`: an agent's browser measured them. `keepalive` outlives the page, up to 64 KiB. */
export async function sendPageRecords(records: PageRecord[], isAgent: boolean, { keepalive = false } = {}): Promise<void> {
  await post("/perf/records", { is_agent: isAgent, records }, { keepalive })
}
