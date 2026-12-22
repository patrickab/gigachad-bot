// A thread's workspace controls in the Pi tab's top bar (contract thread-workspaces): Review, Merge and the workspace's state.
// - Hands `ThreadWorkspaceControls` to the bar's place (`usePlaceInPiTopBar` of ./PiTopBar), so `PiTab.tsx`'s `ThreadTab` only
//   calls it; the controls read the thread's shared workspace state and show nothing without a workspace
// - Outside a Pi tab's bar (no `PiTopBarPlaceContext` provider) nothing shows
"use client"

import { useMemo } from "react"
import { usePlaceInPiTopBar } from "./PiTopBar"
import { ThreadWorkspaceControls } from "./ThreadWorkspaceControls"

export function useThreadWorkspace(threadId: string): void {
  const controls = useMemo(() => <ThreadWorkspaceControls threadId={threadId} />, [threadId])
  usePlaceInPiTopBar(controls)
}
