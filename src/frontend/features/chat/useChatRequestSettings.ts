// The user's image and search settings as the fields every chat request carries, current whenever a setting changes.
"use client"

import { useMemo } from "react"
import type { ChatRequest } from "@/lib/domain/types"
import { useUserSetting } from "@/lib/settings/userSettings"

export function useChatRequestSettings(): Pick<ChatRequest, "downscale_images" | "tool_options"> {
  const [downscale_images] = useUserSetting("downscale_images")
  const [search_domain] = useUserSetting("search_domain")
  const [search_system_instructions] = useUserSetting("search_system_instructions")
  return useMemo(
    () => ({ downscale_images, tool_options: { search_domain, search_system_instructions } }),
    [downscale_images, search_domain, search_system_instructions],
  )
}
