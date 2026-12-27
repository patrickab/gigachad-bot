// The findings of the front thread's repository at a glance: how many of which weight, where they lie, and a card for each.
// - Tiles count each level and filter by it; the map has one square per finding in a row per category; both open or filter the cards below
// - Local shows what the thread's sessions saw and falls back to the repository's when there is none, which it says (device setting `findingsScope`)
// - Order is the backend's (contract findings-panel). Read again every 10 s while shown, so findings an agent settles go without a reload
// - A dismissed finding is hidden while its undo runs and its write is on the way; when it stops being pending the panel is read
//   at once, so a refusal shows what is really open
"use client"

import { useState, type ReactNode } from "react"
import { EyeOff, Wrench, Zap } from "lucide-react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_CLASS, LIBRARY_ICON_CLASS, LibraryCard, LibraryCards, LibraryNote, LibraryScroll, LibrarySearch, LibrarySection } from "@/components/ui/Library"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { usePolling } from "@/hooks/usePolling"
import { useStore } from "@/hooks/useStore"
import { readFindingsPanel, type FindingHead, type FindingsPanel, type PanelSection } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { cn, describeError } from "@/lib/utils"
import { frontThread, type FrontThread } from "../frontThread"
import { useThreadSessionIds } from "../useThreadWork"
import { CleanUpButton, FindingActionsContext, findingKey, openFindings, SelectFindings, SelectionControls, useFindingActions, useFindingActionsContext, withoutFindings } from "./FindingActions"
import { byCategory, findingPath, findingsOf, isQuickWin, levelOf, levelsOf, type FindingSource } from "./findingLevels"

const REFRESH_MS = 10_000
const SCOPES = [["local", "Local"], ["global", "Global"]] as const
const NO_SESSIONS: readonly string[] = []
const QUICK_WINS = "quick wins"

interface OverviewProps {
  isShown: boolean
  /** `findingPath` of the finding on screen beside the overview. */
  shownPath: string | null
  onOpen: (repo: string, finding: FindingHead) => void
}

export function FindingsOverview(props: OverviewProps) {
  const thread = useStore(frontThread)
  return (
    <section aria-label="Findings" className={cn(LIBRARY_CLASS, "min-w-0 flex-col")}>
      {thread === null
        ? <LibraryScroll><LibraryNote>Open an agent&apos;s chat to see the findings of its repository.</LibraryNote></LibraryScroll>
        : thread.threadId === null
          ? <RepositoryFindings key={thread.repo} thread={thread} ownIds={NO_SESSIONS} {...props} />
          : <ThreadFindings key={thread.repo} thread={thread} threadId={thread.threadId} {...props} />}
    </section>
  )
}

function ThreadFindings({ threadId, ...props }: { thread: FrontThread; threadId: string } & OverviewProps) {
  return <RepositoryFindings {...props} ownIds={useThreadSessionIds(threadId)} />
}

function RepositoryFindings({ thread, ownIds, isShown, shownPath, onOpen }: { thread: FrontThread; ownIds: readonly string[] } & OverviewProps) {
  const { repo, insert } = thread
  const [scope, setScope] = useDeviceSetting(DEVICE_SETTINGS.findingsScope)
  const [chosenExploration, setChosenExploration] = useState<string>()
  const [isClosedShown, setClosedShown] = useState(false)
  const [lastRead, setLastRead] = useState<{ key: string; panel: FindingsPanel } | null>(null)
  const [error, setError] = useState<string | null>(null)
  // Each count reads the panel again at once
  const [readCount, setReadCount] = useState(0)
  const readAgain = () => setReadCount((count) => count + 1)
  // Another scope's or thread's findings must not stand under this one's name
  const readKey = [scope, ...scope === "local" ? ownIds : []].join(" ")
  const readPanel = lastRead?.key === readKey ? lastRead.panel : null
  const { pending } = useUndoDelete()
  const pendingKeys = readPanel === null ? [] : openFindings(readPanel).map(findingKey).filter(pending)
  const panel = readPanel && withoutFindings(readPanel, new Set(pendingKeys))
  const changeRead = (change: (panel: FindingsPanel) => FindingsPanel) => setLastRead((read) => read && { ...read, panel: change(read.panel) })
  const { actions, error: actionError, keepOpenSelected, dialog } = useFindingActions({
    repo, onFix: insert, readAgain, onDismissed: (keys) => changeRead((read) => withoutFindings(read, keys)),
  })
  const open: PanelSection[] = isClosedShown ? ["medium", "closedByExplainer"] : ["medium"]
  usePolling(async (signal) => {
    try {
      const read = await readFindingsPanel(repo, { sessions: scope === "local" ? ownIds : undefined, exploration: chosenExploration, open })
      if (signal.aborted) return
      setLastRead({ key: readKey, panel: read })
      keepOpenSelected(read)
      setError(null)
    } catch (cause) {
      if (!signal.aborted) setError(describeError(cause))
    }
  }, { intervalMs: REFRESH_MS, active: isShown, restartKey: [readKey, chosenExploration, readCount, ...open, ...pendingKeys].join(" ") })

  const [query, setQuery] = useState("")
  const onCleanUpAnswered = (isStarted: boolean) => {
    if (isStarted) changeRead((read) => ({ ...read, isCleanUpRunning: true }))
    readAgain()
  }

  return (
    <FindingActionsContext value={actions}>
      <LibrarySearch label="Search findings" query={query} onQuery={setQuery} actions={(
        <ViewSwitch label="Findings of" value={scope} onChange={setScope} options={SCOPES} {...ROW_SWITCH_CLASSES} />
      )} />
      <LibraryScroll>
        {error !== null && <p role="alert" className="px-2 text-xs text-danger">{`Could not read the findings: ${error}`}</p>}
        <ErrorText className="px-2">{actionError}</ErrorText>
        {panel === null && error === null && <LoadingPlaceholder />}
        {panel !== null && (
          <Findings
            panel={panel} query={query} isFallback={scope === "local" && panel.scope === "repository"} isShown={(finding) => shownPath === findingPath(repo, finding)}
            onOpen={(finding) => onOpen(repo, finding)} onChooseExploration={setChosenExploration} onShowClosed={setClosedShown}
            cleanUp={<CleanUpButton repo={repo} isReady isRunning={panel.isCleanUpRunning} onAnswered={onCleanUpAnswered} />}
          />
        )}
      </LibraryScroll>
      {dialog}
    </FindingActionsContext>
  )
}

const isMatch = ({ number, title, place, category }: FindingHead, query: string) =>
  query.toLowerCase().split(/\s+/).every((word) => `${number} ${title} ${place} ${category}`.toLowerCase().includes(word))

function Findings({ panel, query, isFallback, isShown, onOpen, onChooseExploration, onShowClosed, cleanUp }: {
  panel: FindingsPanel
  query: string
  /** The session has none, so these are the repository's. */
  isFallback: boolean
  isShown: (finding: FindingHead) => boolean
  onOpen: (finding: FindingHead) => void
  onChooseExploration: (exploration: string) => void
  onShowClosed: (isShown: boolean) => void
  cleanUp: ReactNode
}) {
  const [chosenSource, setSource] = useState<FindingSource>()
  const [chosenLevel, setLevel] = useState<string | null>(null)
  const [chosenCategory, setCategory] = useState<string | null>(null)
  const { important, medium, explored, closedByExplainer, categories, exploration, explorations } = panel
  const reportedCount = important.refs.length + medium.refs.length
  if (reportedCount + closedByExplainer.refs.length + categories.length === 0 && exploration === null) {
    return <LibraryNote>No findings yet. Run /explore to search this repository.</LibraryNote>
  }
  const source = chosenSource ?? (reportedCount === 0 && explored.refs.length > 0 ? "explored" : "reported")
  const all = findingsOf(source, panel)
  const isAtLevel = (finding: FindingHead, id: string) => id === QUICK_WINS ? isQuickWin(source, finding) : levelOf(source, finding).id === id
  // A filter without findings left has no control to undo it, so it no longer counts
  const level = chosenLevel !== null && all.some((finding) => isAtLevel(finding, chosenLevel)) ? chosenLevel : null
  const category = chosenCategory !== null && all.some((finding) => finding.category === chosenCategory) ? chosenCategory : null
  const shown = all.filter((finding) => isMatch(finding, query.trim()) && (level === null || isAtLevel(finding, level)) && (category === null || finding.category === category))
  const chooseSource = (next: FindingSource) => {
    setSource(next)
    setLevel(null)
    setCategory(null)
  }
  const toggle = (current: string | null, next: string) => current === next ? null : next
  return (
    <div className="flex min-w-0 flex-col gap-2">
      {isFallback && <LibraryNote>This session has no findings. These are the repository&apos;s.</LibraryNote>}
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 px-2">
        <ViewSwitch label="Kind of findings" value={source} onChange={chooseSource} className="flex gap-3" buttonClass="text-xs font-medium transition-colors" activeClass="text-ink"
          options={[["reported", `Reported ${reportedCount}`], ["explored", `Explored ${explored.refs.length}`]]} />
        {cleanUp}
      </div>
      {source === "explored" && explorations.length > 1 && exploration !== null && (
        <StyledSelect ariaLabel="Exploration" quiet value={exploration} onChange={onChooseExploration} options={explorations.map((path) => ({ value: path, label: baseName(path) }))} />
      )}
      {all.length > 0 && <>
        <div role="group" aria-label="Filter by weight" className="flex gap-1.5">
          {levelsOf(source).map(({ id, label, inkClass }) => {
            const count = all.filter((finding) => isAtLevel(finding, id)).length
            return (count > 0 || id !== "unrated") && <Tile key={id} label={label} count={count} inkClass={inkClass} isChosen={level === id} onClick={() => setLevel(toggle(level, id))} />
          })}
          <Tile label="Quick" title="Quick wins: worth a lot for a small fix" count={all.filter((finding) => isQuickWin(source, finding)).length} inkClass="text-ink" isChosen={level === QUICK_WINS} onClick={() => setLevel(toggle(level, QUICK_WINS))} />
        </div>
        <FindingsMap source={source} findings={all} shown={new Set(shown)} category={category} isOpen={isShown} onCategory={(next) => setCategory(toggle(category, next))} onOpen={onOpen} />
        <div className="px-2"><SelectionControls open={shown} /></div>
      </>}
      {all.length === 0 && <LibraryNote>{source === "reported" ? "No open reported findings." : "No open findings in this exploration."}</LibraryNote>}
      {all.length > 0 && shown.length === 0 && <LibraryNote>No matches</LibraryNote>}
      <div>
        {levelsOf(source).map(({ id, label }) => {
          const findings = shown.filter((finding) => levelOf(source, finding).id === id)
          return findings.length > 0 && (
            <LibrarySection key={id} name={label} count={findings.length} actions={<SelectFindings findings={findings} label={`Select all ${label.toLowerCase()} findings`} className="mr-2" />}>
              <LibraryCards label={`${label} findings`}>
                {findings.map((finding) => <li key={findingKey(finding)}><FindingCard source={source} finding={finding} isShown={isShown(finding)} onOpen={() => onOpen(finding)} /></li>)}
              </LibraryCards>
            </LibrarySection>
          )
        })}
        {source === "reported" && closedByExplainer.refs.length > 0 && (
          <LibrarySection name="Closed by the explainer" count={closedByExplainer.refs.length} defaultOpen={false} onOpenChange={onShowClosed}>
            {closedByExplainer.findings === null ? <LoadingPlaceholder /> : (
              <LibraryCards label="Findings closed by the explainer">
                {closedByExplainer.findings.map((finding) => (
                  <li key={findingKey(finding)}><LibraryCard isMuted title={finding.title} summary={finding.closedReason} isShown={isShown(finding)} onOpen={() => onOpen(finding)} /></li>
                ))}
              </LibraryCards>
            )}
          </LibrarySection>
        )}
        {source === "reported" && <TrackRecord categories={categories} />}
      </div>
    </div>
  )
}

/** A level's number, which shows only its findings once pressed. */
function Tile({ label, title, count, inkClass, isChosen, onClick }: { label: string; title?: string; count: number; inkClass: string; isChosen: boolean; onClick: () => void }) {
  return (
    <button type="button" title={title} aria-pressed={isChosen} disabled={count === 0} onClick={onClick}
      className={cn("min-w-0 flex-1 rounded-lg bg-surface-elevated px-2 py-1.5 text-left transition-colors hover:bg-hover disabled:pointer-events-none")}>
      <span className={cn("block text-lg font-semibold leading-6 tabular-nums", count === 0 ? "text-ink-faint" : inkClass)}>{count}</span>{" "}
      <span className={cn("block truncate text-[11px]", isChosen ? "font-medium text-ink" : "text-ink-subtle")}>{label}</span>
    </button>
  )
}

/** Where the findings lie: a row per category with a square per finding in its level's color, those the filters hide dimmed. */
function FindingsMap({ source, findings, shown, category, isOpen, onCategory, onOpen }: {
  source: FindingSource
  findings: readonly FindingHead[]
  shown: ReadonlySet<FindingHead>
  category: string | null
  isOpen: (finding: FindingHead) => boolean
  onCategory: (category: string) => void
  onOpen: (finding: FindingHead) => void
}) {
  return (
    <ul aria-label="Findings by category" className="grid grid-cols-[minmax(0,8rem)_1fr] gap-x-3 gap-y-1.5 px-2 py-1">
      {byCategory(findings).map(([name, members]) => (
        <li key={name} className="contents">
          <button type="button" aria-pressed={category === name} onClick={() => onCategory(name)}
            className={cn("truncate text-left text-xs transition-colors hover:text-ink", category === name ? "text-ink" : "text-ink-subtle")}>
            {name}
          </button>
          {/* A shortcut for the mouse: the cards below are the way for keyboard and screen reader */}
          <span aria-hidden className="flex flex-wrap content-center gap-[3px]">
            {members.map((finding) => (
              <button key={findingKey(finding)} type="button" tabIndex={-1} title={`${finding.number} ${finding.title}`} onClick={() => onOpen(finding)}
                className={cn("h-2.5 w-2.5 rounded-[3px] transition-opacity hover:opacity-70", levelOf(source, finding).markClass, !shown.has(finding) && "opacity-20", isOpen(finding) && "scale-140")} />
            ))}
          </span>
        </li>
      ))}
    </ul>
  )
}

/** The first sentence or so of a Markdown text, without its marks. */
const plainText = (markdown: string) => markdown.replace(/[*`#$]/g, "").replace(/\s+/g, " ").trim()

function FindingCard({ source, finding, isShown, onOpen }: { source: FindingSource; finding: FindingHead; isShown: boolean; onOpen: () => void }) {
  const { isBusy, isSelected, fix, dismiss } = useFindingActionsContext()
  const { number, title, place, explanation, explanationState, sightings, isOutdated } = finding
  const isPicked = isSelected(finding)
  const select = <SelectFindings findings={[finding]} label={`Select finding ${number}`} className="mx-1" />
  const notes = [
    sightings > 1 && `seen ${sightings} times`, isOutdated && "may be outdated",
    explanationState === "waiting" && "being explained", explanationState === "failed" && "could not be explained",
  ].filter(Boolean).join(" · ")
  return (
    <LibraryCard
      title={title} label={`Finding ${number}: ${title}`} isShown={isShown} onOpen={onOpen}
      summary={explanation && plainText(explanation.problem)}
      control={isPicked ? select : <span aria-hidden className={cn("mt-1 h-2 w-2 rounded-[2px]", levelOf(source, finding).markClass)} />}
      actions={<>
        {!isPicked && select}
        <IconButton icon={Wrench} label={`Fix finding ${number}`} disabled={isBusy} className={LIBRARY_ICON_CLASS} onClick={() => fix([finding])} />
        <IconButton icon={EyeOff} label={`Dismiss finding ${number}`} className={LIBRARY_ICON_CLASS} onClick={() => dismiss([finding])} />
      </>}
      footer={<>
        <span className="shrink-0 tabular-nums">{number}</span>
        {isQuickWin(source, finding) && <span className="flex shrink-0 items-center gap-1 text-ink-muted"><Zap aria-hidden className="h-3 w-3" />Quick win</span>}
        {place !== "" && <span title={place} className="min-w-0 truncate font-mono">{baseName(place)}</span>}
        {notes !== "" && <span className="min-w-0 truncate">{notes}</span>}
      </>}
    />
  )
}

/** What became of the reported findings per category, which shows the kinds of reports that are mostly thrown away. */
function TrackRecord({ categories }: { categories: FindingsPanel["categories"] }) {
  if (categories.length === 0) return null
  return (
    <Disclosure summaryClassName="px-2 text-ink-subtle" summary={<span className="font-medium">Track record</span>}>
      <table aria-label="Reported findings by category" className="w-full text-left text-xs tabular-nums text-ink-subtle">
        <thead className="text-ink-faint"><tr>{["Category", "Reported", "Fixed", "Dismissed", "Not real"].map((name) => <th key={name} scope="col" className="px-2 py-1 font-normal">{name}</th>)}</tr></thead>
        <tbody>
          {categories.map(({ category, reported, fixed, dismissed, notReal }) => {
            const discardedClass = cn("px-2 py-1", (dismissed + notReal) * 2 > reported && "font-medium text-warning")
            return (
              <tr key={category}>
                <th scope="row" className="break-words px-2 py-1 font-normal text-ink">{category}</th>
                <td className="px-2 py-1">{reported}</td><td className="px-2 py-1">{fixed}</td><td className={discardedClass}>{dismissed}</td><td className={discardedClass}>{notReal}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </Disclosure>
  )
}
