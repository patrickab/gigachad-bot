// Records what the user waits for in the page (contract browser-records): views import this entry to mark their places.
// - Before `startPageRecording` every call is a no-op and no request is marked: the share and presentation pages never call it
// - Records hold names of the contract only, never user text, a path or an id: a `key` stays in memory
// - What runs where: `interactions.ts` times, `view.ts` knows what is in front, `requestHeaders.ts` marks requests,
//   `streamMessages.ts` counts what streams receive, `smoothness.ts` observes frames, inputs and memory,
//   `records.ts` buffers and `sending.ts` sends
// - `lib/clientSetup.ts` imports `requestHeaders.ts` and `streamMessages.ts` directly: this entry loads the whole data layer, for the sending
import { getApiBase } from "@/lib/client"
import { startPageLoad } from "./interactions"
import { listenForPresses } from "./presses"
import { isRecording, turnRecordingOn } from "./recording"
import { observeRequests } from "./requestTimings"
import { startSending } from "./sending"
import { followFrames, startSmoothnessRecording } from "./smoothness"
import { setStreaming as noteStreaming } from "./view"

export { cancelInteraction, handOutTrace, interactionPainted, startInteraction } from "./interactions"
export type { InteractionName, PickerKind, SearchKind, Step } from "./interactions"
export { showSurface } from "./view"
export type { Surface } from "./view"

/** Turn recording on for this page load, which starts `app_load`; a repeated call and the prerender change nothing. */
export function startPageRecording(): void {
  if (typeof window === "undefined" || isRecording()) return
  turnRecordingOn()
  listenForPresses()
  observeRequests(getApiBase)
  startSmoothnessRecording()
  startSending()
  startPageLoad()
}

/** Note whether an answer streams in the view in front; its frames are counted meanwhile. */
export function setStreaming(isStreaming: boolean): void {
  noteStreaming(isStreaming)
  if (isStreaming) followFrames()
}
