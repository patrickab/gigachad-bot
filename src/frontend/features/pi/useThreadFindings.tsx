// The findings of a thread's repository in the Pi tab: the top bar's Findings button and the pinned panel it opens.
// - The backend renders the overview as Markdown (open findings by priority, then what was closed or settled); this view only shows it
// - Read again every 10 s while shown in the active tab, so findings an agent settles or closes move without a reload
// - Read only: findings are settled and closed by telling the agent
// - `PiTab.tsx` puts `panel` into `ThreadView`'s `aside` and `openButton` into the tab's top bar
"use client"

import { ListChecks } from "lucide-react"
import { useMemo, useState, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { TopBarPanelButton } from "@/components/ui/PanelToggleButton"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { useTabActive } from "@/contexts/TabContext"
import { PinnedPanel, usePanelTabShown } from "@/features/editor/FilePanel"
import { usePolling } from "@/hooks/usePolling"
import { listExplorations, loadFindingsOverview } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { describeError } from "@/lib/utils"

/** The file panel's last pinned tab, after the diff and the widgets (4). */
const FINDINGS_TAB_ORDER = 5
const FINDINGS_TAB_ID = "findings"
const REFRESH_MS = 10_000

interface ReadFindings {
  explorations: string[]
  /** The exploration shown, null when the repository has none. */
  shown: string | null
  markdown: string
}

async function readFindings(repo: string, chosen: string | null): Promise<ReadFindings> {
  const explorations = await listExplorations(repo)
  const shown = chosen !== null && explorations.includes(chosen) ? chosen : explorations[0] ?? null
  return { explorations, shown, markdown: shown === null ? "" : await loadFindingsOverview(shown) }
}

export function FindingsView({ repo }: { repo: string }) {
  const isTabActive = useTabActive()
  const isPanelShown = usePanelTabShown(FINDINGS_TAB_ID)
  const [chosen, setChosen] = useState<string | null>(null)
  const [findings, setFindings] = useState<ReadFindings | null>(null)
  const [error, setError] = useState<string | null>(null)
  usePolling(async (signal) => {
    try {
      const read = await readFindings(repo, chosen)
      if (signal.aborted) return
      setFindings(read)
      setError(null)
    } catch (cause) {
      if (!signal.aborted) setError(describeError(cause))
    }
  }, { intervalMs: REFRESH_MS, active: isTabActive && isPanelShown, restartKey: `${repo} ${chosen}` })

  return (
    <SidePanelScroll>
      <div className="px-4 py-3">
      {error !== null && <p role="alert" className="text-danger">{`Could not read the findings: ${error}`}</p>}
      {findings === null && error === null && <LoadingPlaceholder />}
      {findings?.shown === null && <p className="text-ink-faint">No findings yet. Run /explore to search this repository.</p>}
      {findings !== null && findings.shown !== null && <>
        {findings.explorations.length > 1 && (
          <StyledSelect
            ariaLabel="Exploration" quiet value={findings.shown} onChange={setChosen}
            options={findings.explorations.map((path) => ({ value: path, label: baseName(path) }))}
          />
        )}
        <LaTeXMarkdown content={findings.markdown} />
      </>}
      </div>
    </SidePanelScroll>
  )
}

/** The Findings panel of a thread whose folder is `repo`, closed until its button is clicked. */
export function useThreadFindings(repo: string): { panel: ReactNode; openButton: ReactNode } {
  const [isOpen, setOpen] = useState(false)
  // Counts the clicks: each one reveals the tab, also while the panel is open behind another
  const [openCount, setOpenCount] = useState(0)
  const panel = useMemo(() => isOpen && (
    <PinnedPanel id={FINDINGS_TAB_ID} label="Findings" icon={ListChecks} order={FINDINGS_TAB_ORDER} onClose={() => setOpen(false)} revealKey={String(openCount)}>
      <FindingsView repo={repo} />
    </PinnedPanel>
  ), [isOpen, openCount, repo])
  const openButton = useMemo(() => (
    <TopBarPanelButton icon={ListChecks} label="Findings" onClick={() => { setOpen(true); setOpenCount((count) => count + 1) }} />
  ), [])
  return { panel, openButton }
}
