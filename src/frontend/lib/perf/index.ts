// Records what the user waits for in the page: views import this entry to mark when an interaction starts and what is shown.
// Before `startPageRecording` every call does nothing. Records never hold user text, a path or an id.
import { getApiBase } from "@/lib/client"
import { startPageLoad } from "./interactions"
import { listenForPresses } from "./presses"
import { isRecording, turnRecordingOn } from "./recording"
import { observeRequests } from "./requestTimings"
import { startSending } from "./sending"
import { followFrames, startSmoothnessRecording } from "./smoothness"
import { setStreaming as noteStreaming } from "./view"

export { cancelInteraction, endInteraction, handOutTrace, interactionPainted, startInteraction } from "./interactions"
export type { InteractionName, PickerKind, SearchKind, Step } from "./interactions"
export { showSurface } from "./view"
export type { Surface } from "./view"

/** Turn recording on for this page load and start `app_load`; a repeated call and the prerender change nothing. */
export function startPageRecording(): void {
  if (typeof window === "undefined" || isRecording()) return
  turnRecordingOn()
  listenForPresses()
  observeRequests(getApiBase)
  startSmoothnessRecording()
  startSending()
  startPageLoad()
}

/** Note whether an answer streams in the view in front. */
export function setStreaming(isStreaming: boolean): void {
  noteStreaming(isStreaming)
  if (isStreaming) followFrames()
}
