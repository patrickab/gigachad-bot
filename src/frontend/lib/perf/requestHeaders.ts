// The two headers that mark every request of the data layer for the performance records (contract browser-records).
// - Both or none, whatever the page does: another set of headers would cost a cross-origin page a new preflight
// - Never loads the data layer: `lib/clientSetup.ts` hands `requestHeaders` to it before it is set up
import { tracingInteraction } from "./interactions"
import { isPressRecent } from "./presses"
import { isRecording } from "./recording"
import { newTrace, noteRequest } from "./requestTimings"
import { viewDetail } from "./view"

export type Cause = "user" | "background"

export const isAgentBrowser = () => navigator.webdriver || navigator.userAgent.includes("HeadlessChrome")

/** A preview (the only app served under a base path) or a browser an agent drives. */
export const isUnwatched = () => Boolean(process.env.NEXT_PUBLIC_BASE_PATH) || isAgentBrowser()

/** Whether what the page does now counts as caused by the user: a rule of time, no proof. */
export function currentCause(): Cause {
  return tracingInteraction() || isPressRecent() ? "user" : "background"
}

/** The headers of a request that starts now, with the trace of the newest running interaction or a fresh one. */
export function requestHeaders(): Record<string, string> {
  if (!isRecording()) return {}
  const calledAt = performance.now()
  const interaction = tracingInteraction()
  const trace = interaction?.trace ?? newTrace()
  const { surface, device, size = "-" } = viewDetail()
  const page = [currentCause(), device, surface, size, ...(isAgentBrowser() ? ["agent"] : [])].join(";")
  if (interaction) {
    interaction.hasHandedOutTrace = true
    interaction.recordingMs += performance.now() - calledAt
  }
  noteRequest(trace)
  return { "X-Trace-Id": trace, "X-Page": page }
}
