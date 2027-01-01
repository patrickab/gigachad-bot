// Starting an agent session from the desktop's or the phone's start view: the thread to create, and its announcement to the
// backend, which prepares the session while the user still types.
"use client"

import { useEffect } from "react"
import { useIsInFront } from "@/contexts/TabContext"
import { announceThread, type ModelRef, type NewThread } from "@/lib/client"
import { useUserSettingsReady } from "@/lib/settings/userSettings"

interface ThreadStart {
  cwd: string
  agent: string | null | undefined
  /** Null leaves it to the backend's default. */
  model: ModelRef | null
  branch: string | null
}

export function newThreadOf({ cwd, agent, model, branch }: ThreadStart): NewThread {
  return { cwd, ...(agent && { agent }), ...(model && { model }), ...(branch && { branch }) }
}

/**
 * Announces `thread` once, and again when it changes or its tab comes to the front; null announces nothing.
 * A component of its own, so that a switch of tabs does not render the start view.
 */
export function AnnouncedThread({ thread }: { thread: NewThread | null }) {
  const isInFront = useIsInFront()
  const areSettingsRead = useUserSettingsReady()
  const body = thread && isInFront && areSettingsRead ? JSON.stringify(thread) : null
  useEffect(() => {
    // A failure only makes the start slower
    if (body) announceThread(JSON.parse(body) as NewThread).catch(() => {})
  }, [body])
  return null
}
