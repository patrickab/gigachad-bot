// The findings of a thread or its whole repository in the Pi tab: the pinned panel and its lasting tab in the file panel.
// - The Local/Global switch (device setting `findingsScope`) picks the scope; a finding recorded before findings named their
//   session shows only under Global
// - The backend renders the overview as Markdown (open findings by priority, then what was closed or settled); this view only shows it
// - Read again every 10 s while shown in the active tab, so findings an agent settles or closes move without a reload
// - Read only: findings are settled and closed by telling the agent
// - `PiTab.tsx` puts the panel into `ThreadView`'s `aside`
"use client"

import { ListChecks } from "lucide-react"
import { useMemo, useState, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { useTabActive } from "@/contexts/TabContext"
import { PanelLauncher, PinnedPanel, usePanelTabShown } from "@/features/editor/FilePanel"
import { usePolling } from "@/hooks/usePolling"
import { listExplorations, loadFindingsOverview } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { describeError } from "@/lib/utils"
import { useThreadSessionIds } from "./useThreadWork"

/** The file panel's last pinned tab, after the diff and the widgets (4). */
const FINDINGS_TAB_ORDER = 5
/** First of the file panel's lasting tabs, before the browser (1), the preview (2) and the factory (3). */
const FINDINGS_LAUNCHER_ORDER = 0
const FINDINGS_TAB_ID = "findings"
const REFRESH_MS = 10_000
const FINDINGS_SCOPES = [["local", "Local"], ["global", "Global"]] as const

type FindingsScope = (typeof FINDINGS_SCOPES)[number][0]

interface ReadFindings {
  /** The scope it was read for. */
  scope: FindingsScope
  explorations: string[]
  /** The exploration shown, null when there is none in the scope. */
  shown: string | null
  markdown: string
}

/** With `sessions` only the findings these recorded. */
async function readFindings(repo: string, chosen: string | null, sessions: readonly string[] | undefined): Promise<Omit<ReadFindings, "scope">> {
  const explorations = await listExplorations(repo, sessions)
  const shown = chosen !== null && explorations.includes(chosen) ? chosen : explorations[0] ?? null
  return { explorations, shown, markdown: shown === null ? "" : await loadFindingsOverview(shown, sessions) }
}

/** The findings of repository `repo`: those recorded by the sessions `ownIds`, or all, as the switch says. */
export function FindingsView({ repo, ownIds }: { repo: string; ownIds: readonly string[] }) {
  const isTabActive = useTabActive()
  const isPanelShown = usePanelTabShown(FINDINGS_TAB_ID)
  const [chosen, setChosen] = useState<string | null>(null)
  const [lastRead, setLastRead] = useState<ReadFindings | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [scope, setScope] = useDeviceSetting(DEVICE_SETTINGS.findingsScope)
  // The other scope's findings must not stand under this one's name, also when another view switched it
  const findings = lastRead?.scope === scope ? lastRead : null
  usePolling(async (signal) => {
    try {
      const read = await readFindings(repo, chosen, scope === "local" ? ownIds : undefined)
      if (signal.aborted) return
      setLastRead({ scope, ...read })
      setError(null)
    } catch (cause) {
      if (!signal.aborted) setError(describeError(cause))
    }
  }, { intervalMs: REFRESH_MS, active: isTabActive && isPanelShown, restartKey: [repo, chosen, scope, ...ownIds].join(" ") })

  const isLocal = scope === "local"
  return (
    <>
      <div className="flex shrink-0 items-center gap-2 px-2 pb-2">
        {findings !== null && findings.shown !== null && findings.explorations.length > 1 && (
          <StyledSelect
            ariaLabel="Exploration" quiet value={findings.shown} onChange={setChosen}
            options={findings.explorations.map((path) => ({ value: path, label: baseName(path) }))}
          />
        )}
        <div className="ml-auto"><ViewSwitch label="Findings of" value={scope} onChange={setScope} options={FINDINGS_SCOPES} {...ROW_SWITCH_CLASSES} /></div>
      </div>
      <SidePanelScroll className="px-4 py-3">
        {error !== null && <p role="alert" className="text-danger">{`Could not read the findings: ${error}`}</p>}
        {findings === null && error === null && <LoadingPlaceholder />}
        {findings?.shown === null && <p className="text-ink-faint">
          {isLocal ? "No findings from this session. Global shows the repository's." : "No findings yet. Run /explore to search this repository."}
        </p>}
        {findings !== null && findings.shown !== null && <LaTeXMarkdown content={findings.markdown} />}
      </SidePanelScroll>
    </>
  )
}

/** The Findings panel of thread `threadId`, whose folder is `repo`, closed until its tab is clicked. */
export function useThreadFindings(threadId: string, repo: string): ReactNode {
  const ownIds = useThreadSessionIds(threadId)
  const [isOpen, setOpen] = useState(false)
  // Counts the clicks: each one reveals the tab, also while the panel is open behind another
  const [openCount, setOpenCount] = useState(0)
  return useMemo(() => <>
    <PanelLauncher id={FINDINGS_TAB_ID} label="Findings" icon={ListChecks} order={FINDINGS_LAUNCHER_ORDER} onOpen={() => { setOpen(true); setOpenCount((count) => count + 1) }} />
    {isOpen && (
      <PinnedPanel id={FINDINGS_TAB_ID} label="Findings" icon={ListChecks} order={FINDINGS_TAB_ORDER} onClose={() => setOpen(false)} revealKey={String(openCount)}>
        <FindingsView repo={repo} ownIds={ownIds} />
      </PinnedPanel>
    )}
  </>, [isOpen, openCount, repo, ownIds])
}
