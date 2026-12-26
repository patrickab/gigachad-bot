// The host button (a computer icon) of a new session's composer: every host of the network (`/api/machines/hosts`), this one marked "(current)".
// - Each host serves its own gigachad and owns its files and threads, so picking one opens its page with a copy of the draft's
//   text (`lib/hostHandoff`); images stay behind. The desktop app changes its server address instead, its drafts are its own
// - Hidden without host access and while there is no second host
// - Also the home of the look all pickers of a new session's composer row share
"use client"

import { Check, Monitor } from "lucide-react"
import { CommandPicker } from "@/components/ui/CommandPicker"
import { useHostAccess } from "@/contexts/SettingsContext"
import { composerDraftText } from "@/features/conversation/composer/useComposerDraft"
import { useResourceOnMount } from "@/hooks/useResource"
import { hostKey, hostsResource, type HostChoice } from "@/lib/client"
import { handoffUrl } from "@/lib/hostHandoff"
import { baseName } from "@/lib/paths"
import { platform } from "@/lib/platform"

/** Trigger and open list of every picker in a new session's composer row. */
export const COMPOSER_PICKER_TRIGGER_CLASS = "h-8 px-2 text-ink-muted hover:bg-surface-elevated hover:text-ink"
export const COMPOSER_PICKER_PANEL_CLASS = "w-72 rounded-2xl border-transparent bg-surface shadow-[var(--shadow-md)]"

export function HostPicker(props: HostPickerProps) {
  return useHostAccess() ? <HostList {...props} /> : null
}

interface HostPickerProps {
  /** The folder picked in the composer; the other host opens its checkout of the same name. */
  repo: string | null
  /** Whose draft goes along. */
  draftKey: string
}

function HostList({ repo, draftKey }: HostPickerProps) {
  const { value: hosts } = useResourceOnMount(hostsResource)
  const current = hosts?.find((host) => host.is_current)
  if (!hosts || !current || hosts.length < 2) return null

  const open = ({ origin, is_current: isCurrent }: HostChoice): boolean => {
    if (isCurrent) return true
    if (!origin) return false
    if (platform.kind === "desktop") void platform.setServerOrigin(origin)
    else window.location.assign(handoffUrl(origin, { repo: repo && baseName(repo), text: composerDraftText(draftKey) }))
    return true
  }
  return <CommandPicker
    triggerLabel={`Host: ${current.name}`}
    triggerContent={<Monitor aria-hidden className="h-4 w-4" />}
    triggerClassName={COMPOSER_PICKER_TRIGGER_CLASS}
    label="Host"
    placement="below"
    groups={[{ key: "hosts", items: hosts }]}
    itemKey={hostKey}
    initialKey={hostKey(current)}
    searchPlaceholder="Search hosts…"
    searchText={(host) => `${host.name} ${host.address ?? ""}`}
    renderItem={(host) => <span aria-disabled={!host.is_current && !host.origin} className="flex min-w-0 flex-1 items-center gap-2 aria-disabled:opacity-50">
      <span className="min-w-0 flex-1">
        <span className="block truncate text-[13px] leading-5">{host.name}{host.is_current && <span className="text-ink-faint"> (current)</span>}</span>
        {host.address && <span className="block truncate text-[10px] text-ink-faint">{host.address}</span>}
      </span>
      {host.is_current ? <Check aria-hidden className="h-3.5 w-3.5 shrink-0 text-ink-muted" /> : !host.origin && <span className="shrink-0 text-[11px] text-ink-faint">Not reachable</span>}
    </span>}
    onPick={open}
    panelClassName={COMPOSER_PICKER_PANEL_CLASS}
  />
}
