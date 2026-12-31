// The name an attachment is shown under, on chips, message tiles and previews.
"use client"

import { useDisplayName } from "@/contexts/ProjectContext"
import { useSteadyTab } from "@/contexts/TabContext"
import type { Attachment } from "@/lib/domain/types"

/** The display name the tab's project gives a referenced file, else the attachment's name. */
export function useAttachmentLabel(attachment: Attachment): string {
  const slug = useSteadyTab()?.tab.projectSlug
  const shownName = useDisplayName()
  return (attachment.vaultPath && shownName(slug, attachment.vaultPath)) || attachment.name
}
