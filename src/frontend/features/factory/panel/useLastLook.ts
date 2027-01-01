// When the owner last looked at a factory list, so that it can tell what landed since. Kept per device.
// - The time moves when the list is left, never while it is read, and only up to the newest landing it showed
// - A glance, such as a click through to somewhere else, does not count
"use client"

import { useLayoutEffect, useRef, useState } from "react"
import { readStorage, writeStorage } from "@/lib/storage"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"

const STORAGE_KEY = DEVICE_SETTINGS.factoryLastLook.key
const GLANCE_MS = 1000
/** What a list shows as new that was never looked at on this device. */
const FIRST_LOOK_BACK_MS = 24 * 60 * 60 * 1000
const MAX_LISTS = 50

function storedLooks(): [string, number][] {
  try {
    const parsed: unknown = JSON.parse(readStorage(STORAGE_KEY) ?? "{}")
    if (typeof parsed !== "object" || parsed === null) return []
    return Object.entries(parsed).filter((look): look is [string, number] => typeof look[1] === "number")
  } catch {
    return []
  }
}

const lastLookAt = (list: string): number =>
  new Map(storedLooks()).get(list) ?? Date.now() - FIRST_LOOK_BACK_MS

function advanceLook(list: string, newestLandingMs: number) {
  const lookedAtMs = Math.max(new Map(storedLooks()).get(list) ?? newestLandingMs, newestLandingMs)
  const otherLooks = storedLooks().filter(([name]) => name !== list)
  writeStorage(STORAGE_KEY, JSON.stringify(Object.fromEntries([...otherLooks, [list, lookedAtMs]].slice(-MAX_LISTS))))
}

/** Until when `list` was seen before this look at it, in ms since the epoch. `newestLandingMs`: of what it shows now, null for none. */
export function useLastLook(list: string, isShown: boolean, newestLandingMs: number | null): number {
  const shownList = isShown ? list : null
  const [look, setLook] = useState(() => ({ shownList, lastLookMs: lastLookAt(list) }))
  if (look.shownList !== shownList) setLook({ shownList, lastLookMs: shownList === null ? look.lastLookMs : lastLookAt(shownList) })
  const newest = useRef(newestLandingMs)
  // A layout effect, as its cleanup runs before the next one below writes the landing of another list
  useLayoutEffect(() => {
    if (shownList === null) return
    const enteredAtMs = Date.now()
    const leave = () => {
      const isGlance = Date.now() - enteredAtMs < GLANCE_MS
      if (!isGlance && newest.current !== null) advanceLook(shownList, newest.current)
    }
    window.addEventListener("pagehide", leave)
    return () => {
      window.removeEventListener("pagehide", leave)
      leave()
    }
  }, [shownList])
  useLayoutEffect(() => { newest.current = newestLandingMs }, [newestLandingMs])
  return look.lastLookMs
}
