// Whether the sidebar's projects list their chats, agents and worktrees.
"use client"

import { useNeovimSetting } from "./SettingsContext"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"

/** Until the user chose, they show unless the Neovim editor is on: its users open sessions with the pickers. */
export function useShowsSessions(): [boolean, (isShown: boolean) => void] {
  const isNeovimOn = useNeovimSetting().enabled
  const [chosen, setChosen] = useDeviceSetting(DEVICE_SETTINGS.sidebarSessions)
  return [chosen === "auto" ? !isNeovimOn : chosen === "shown", (isShown) => setChosen(isShown ? "shown" : "hidden")]
}
