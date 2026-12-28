// Tells the tab stack how each tab shows while another one comes to the front: dissolving in, still visible behind it, or not at all.
"use client"

import { useState, useSyncExternalStore } from "react"

export const WORKSPACE_SWITCH_MS = 160

function subscribeReducedMotion(onChange: () => void) {
  const media = window.matchMedia?.("(prefers-reduced-motion: reduce)")
  media?.addEventListener("change", onChange)
  return () => media?.removeEventListener("change", onChange)
}

function prefersReducedMotion() {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? true
}

/** How the tab `activeId` dissolves in over the one in front before it. Reduced motion skips the dissolve. */
export function useWorkspaceSwitch(activeId: string) {
  const reducesMotion = useSyncExternalStore(subscribeReducedMotion, prefersReducedMotion, () => true)
  const [{ incomingId, outgoingId }, setSwitch] = useState<{ incomingId: string; outgoingId: string | null }>({ incomingId: activeId, outgoingId: null })

  // Set while rendering, so the dissolve begins in the commit that brings the tab to the front
  if (activeId !== incomingId) setSwitch({ incomingId: activeId, outgoingId: reducesMotion ? null : incomingId })
  else if (reducesMotion && outgoingId !== null) setSwitch({ incomingId, outgoingId: null })

  /** Ends the switch once the incoming tab `id` finished dissolving in. */
  const onAnimationEnd = (id: string, animationName: string) => {
    if (animationName !== "workspace-dissolve-in") return
    setSwitch((current) => current.incomingId === id ? { ...current, outgoingId: null } : current)
  }

  const activePhase = outgoingId === null ? "idle" : "incoming"
  const phaseOf = (id: string) => id === activeId ? activePhase : "outgoing"
  const isShown = (id: string) => id === activeId || id === outgoingId

  return { phaseOf, isShown, onAnimationEnd }
}
