// The findings of a thread or its whole repository in the Pi tab: the pinned panel and its lasting tab in the file panel.
// - The Local/Global switch (device setting `findingsScope`) picks the scope; a finding recorded before findings named their
//   session shows only under Global. Local falls back to the repository's when the session has none, and says so
// - Order and sections are the backend's (contract findings-panel); `findings/` draws them
// - Read again every 10 s while shown in the active tab, so findings an agent settles or closes move without a reload; a
//   collapsed section and a finding's details are read only once opened
// - Findings are fixed, dismissed and reopened here (`findings/FindingActions.tsx`); Fix only hands a message to the composer (`onFix`)
// - A dismissed finding is hidden while its undo runs and its write is on the way, then read as closed; when it stops being
//   pending the panel is read at once, so a refusal shows what is really open
// - `PiTab.tsx` puts the panel into `ThreadView`'s `aside`
"use client"

import { ListChecks } from "lucide-react"
import { useCallback, useMemo, useState, type ReactNode } from "react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { useTabActive } from "@/contexts/TabContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { PanelLauncher, PinnedPanel, usePanelTabShown, usePanelView } from "@/features/editor/FilePanel"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import { usePolling } from "@/hooks/usePolling"
import { readFindingsPanel, type FindingsPanel, type PanelSection } from "@/lib/client"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { describeError } from "@/lib/utils"
import { FindingsFolderContext } from "./findings/Finding"
import { CleanUpButton, FindingActionsContext, findingKey, openFindings, SelectionControls, useFindingActions, withoutFindings } from "./findings/FindingActions"
import { CategoryOverview, CollapsedFindings, ExploredFindings, ImportantFindings } from "./findings/FindingSections"
import { useThreadSessionIds } from "./useThreadWork"

/** The file panel's last pinned tab, after the diff and the widgets (4). */
const FINDINGS_TAB_ORDER = 5
/** First of the file panel's lasting tabs, before the browser (1), the preview (2) and the factory (3). */
const FINDINGS_LAUNCHER_ORDER = 0
const FINDINGS_TAB_ID = "findings"
const REFRESH_MS = 10_000
const FINDINGS_SCOPES = [["local", "Local"], ["global", "Global"]] as const

type FindingsScope = (typeof FINDINGS_SCOPES)[number][0]

interface ReadPanel {
  /** The scope it was read for. */
  scope: FindingsScope
  panel: FindingsPanel
}

/** The findings of repository `repo`: those seen by the sessions `ownIds`, or all, as the switch says; `onFix` takes the message that asks to fix some. */
export function FindingsView({ repo, ownIds, onFix }: { repo: string; ownIds: readonly string[]; onFix: (message: string) => void }) {
  const isTabActive = useTabActive()
  const isPanelShown = usePanelTabShown(FINDINGS_TAB_ID)
  const repositories = usePiRepositories()
  const [chosenExploration, setChosenExploration] = useState<string>()
  const [openSections, setOpenSections] = useState<readonly PanelSection[]>([])
  const [lastRead, setLastRead] = useState<ReadPanel | null>(null)
  const [error, setError] = useState<string | null>(null)
  // Each count reads the panel again at once
  const [readCount, setReadCount] = useState(0)
  const readAgain = () => setReadCount((count) => count + 1)
  const [scope, setScope] = useDeviceSetting(DEVICE_SETTINGS.findingsScope)
  // The other scope's findings must not stand under this one's name, also when another view switched it
  const readPanel = lastRead?.scope === scope ? lastRead.panel : null
  const { pending } = useUndoDelete()
  const pendingKeys = readPanel === null ? [] : openFindings(readPanel).map(findingKey).filter(pending)
  const panel = readPanel && withoutFindings(readPanel, new Set(pendingKeys))
  const changeRead = (change: (panel: FindingsPanel) => FindingsPanel) => setLastRead((read) => read && { ...read, panel: change(read.panel) })
  const { actions, error: actionError, keepOpenSelected, dialog } = useFindingActions({
    repo, onFix, readAgain, onDismissed: (keys) => changeRead((read) => withoutFindings(read, keys)),
  })
  const folder = useMemo(() => ({ repo, checkout: piSessionRepository({ cwd: repo }, repositories)?.path ?? repo }), [repo, repositories])
  usePolling(async (signal) => {
    try {
      const read = await readFindingsPanel(repo, { sessions: scope === "local" ? ownIds : undefined, exploration: chosenExploration, open: openSections })
      if (signal.aborted) return
      setLastRead({ scope, panel: read })
      keepOpenSelected(read)
      setError(null)
    } catch (cause) {
      if (!signal.aborted) setError(describeError(cause))
    }
  }, { intervalMs: REFRESH_MS, active: isTabActive && isPanelShown, restartKey: [repo, chosenExploration, scope, readCount, ...openSections, ...ownIds, ...pendingKeys].join(" ") })

  const onCleanUpAnswered = (isStarted: boolean) => {
    if (isStarted) changeRead((read) => ({ ...read, isCleanUpRunning: true }))
    readAgain()
  }

  return (
    <FindingActionsContext value={actions}>
      <div className="flex shrink-0 flex-wrap items-center gap-x-2 gap-y-1 px-4 pb-2">
        {panel !== null && <SelectionControls open={openFindings(panel)} />}
        <CleanUpButton repo={repo} isReady={panel !== null} isRunning={panel?.isCleanUpRunning ?? false} onAnswered={onCleanUpAnswered} />
        <ViewSwitch label="Findings of" value={scope} onChange={setScope} options={FINDINGS_SCOPES} {...ROW_SWITCH_CLASSES} />
        <ErrorText className="basis-full">{actionError}</ErrorText>
      </div>
      <SidePanelScroll className="px-4 py-3">
        {error !== null && <p role="alert" className="text-danger">{`Could not read the findings: ${error}`}</p>}
        {panel === null && error === null && <LoadingPlaceholder />}
        {panel !== null && (
          <FindingsFolderContext value={folder}>
            <FindingsSections
              panel={panel} isFallback={scope === "local" && panel.scope === "repository"}
              openSections={openSections} onOpenSections={setOpenSections} onChooseExploration={setChosenExploration}
            />
          </FindingsFolderContext>
        )}
      </SidePanelScroll>
      {dialog}
    </FindingActionsContext>
  )
}

/** The panel's sections, reported findings first; `isFallback`: the session has none, so these are the repository's. */
function FindingsSections({ panel, isFallback, openSections, onOpenSections, onChooseExploration }: {
  panel: FindingsPanel
  isFallback: boolean
  openSections: readonly PanelSection[]
  onOpenSections: (sections: readonly PanelSection[]) => void
  onChooseExploration: (exploration: string) => void
}) {
  const { important, medium, closedByExplainer, exploration, categories } = panel
  const hasOpenReported = important.refs.length + medium.refs.length > 0
  const hasAny = hasOpenReported || closedByExplainer.refs.length > 0 || exploration !== null || categories.length > 0
  if (!hasAny) return <p className="text-xs text-ink-faint">No findings yet. Run /explore to search this repository.</p>
  return (
    <div className="flex min-w-0 flex-col gap-4">
      {isFallback && <p className="text-xs text-ink-faint">This session has no findings. These are the repository&apos;s.</p>}
      {!hasOpenReported && <p className="text-xs text-ink-faint">No open reported findings.</p>}
      <ImportantFindings section={important} />
      <div className="flex min-w-0 flex-col empty:hidden">
        <CollapsedFindings label="Medium" name="medium" section={medium} openSections={openSections} onOpenSections={onOpenSections} />
        <CollapsedFindings label="Closed by the explainer" name="closedByExplainer" section={closedByExplainer} openSections={openSections} onOpenSections={onOpenSections} />
        <CategoryOverview categories={categories} />
      </div>
      <ExploredFindings panel={panel} onChoose={onChooseExploration} />
    </div>
  )
}

/** The Findings panel of thread `threadId`, whose folder is `repo`, closed until its tab is clicked or `i` is pressed, which also closes it (`f` belongs to the click hints). Pass a stable `onFix`. */
export function useThreadFindings(threadId: string, repo: string, onFix: (message: string) => void): ReactNode {
  const ownIds = useThreadSessionIds(threadId)
  const [isOpen, setOpen] = useState(false)
  const { open, close, toggle } = usePanelView(FINDINGS_TAB_ID, useCallback(() => setOpen(true), []), useCallback(() => setOpen(false), []))
  usePlainKeys({ i: toggle })
  return useMemo(() => <>
    <PanelLauncher id={FINDINGS_TAB_ID} label="Findings" icon={ListChecks} order={FINDINGS_LAUNCHER_ORDER} onOpen={open} />
    {isOpen && (
      <PinnedPanel id={FINDINGS_TAB_ID} label="Findings" icon={ListChecks} order={FINDINGS_TAB_ORDER} onClose={close}>
        <FindingsView repo={repo} ownIds={ownIds} onFix={onFix} />
      </PinnedPanel>
    )}
  </>, [isOpen, open, close, repo, ownIds, onFix])
}
