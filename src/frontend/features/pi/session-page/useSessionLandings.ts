// What landed of a session's work, read from the factory.
"use client"

import type { SessionLanding } from "agent-factory/answers"
import { useRefreshed } from "@/hooks/useRefreshed"
import { callFactory } from "@/lib/client"

/** Each read starts a factory process on the host. */
export const FACTORY_REFRESH_MS = 60_000

/** The landings under any of the session's `ownIds`, newest first. */
export const useSessionLandings = (ownIds: readonly string[], active: boolean) =>
  useRefreshed(ownIds.join(" "), async () => {
    const { landings } = await callFactory<{ landings: SessionLanding[] }>("repos.landings", { origins: ownIds })
    return landings.toSorted((first, second) => Date.parse(second.at) - Date.parse(first.at))
  }, { intervalMs: FACTORY_REFRESH_MS, active, fallback: "Could not read what landed" })
