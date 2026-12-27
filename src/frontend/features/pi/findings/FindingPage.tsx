// One finding to read and act on, the content beside the findings overview: what is wrong, what to do about it, and the proof.
// - Leads with the explainer's words where there are any; the report as the agent wrote it then folds away below
// - Evidence opens in the front thread's file panel, relative to the repository's primary checkout; Fix goes into that thread's composer
"use client"

import { useState, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure } from "@/components/ui/Disclosure"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { LIBRARY_CARD_CLASS, LIBRARY_CLASS, LibraryPageHead } from "@/components/ui/Library"
import { PairedResult, ShellCommand } from "@/features/conversation/tools/DiffView"
import { piSessionRepository, usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useIsMounted } from "@/hooks/useIsMounted"
import { usePolling } from "@/hooks/usePolling"
import { useStore } from "@/hooks/useStore"
import { readFindingDetails, type Explanation, type FindingDetails } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"
import { frontThread } from "../frontThread"
import { FindingActionsContext, OpenFindingButtons, ReopenButton, useFindingActions } from "./FindingActions"
import { levelOf, sourceOf, type OpenedFinding } from "./findingLevels"

/** An agent that settles it or its explanation arriving shows without a reload. */
const REFRESH_MS = 30_000
const nothing = () => {}

/** `onDismissed` and `onReopened` hear that the finding was closed or opened, unless the page shows another one by then. */
export function FindingPage({ repo, exploration, id, closedReason, isShown, onDismissed, onReopened }: { isShown: boolean; onDismissed: () => void; onReopened: () => void } & OpenedFinding) {
  const [finding, setFinding] = useState<FindingDetails>()
  const [error, setError] = useState<string | null>(null)
  usePolling(async (signal) => {
    try {
      const [read] = await readFindingDetails(repo, [{ exploration, id }])
      if (signal.aborted) return
      setFinding(read)
      setError(null)
    } catch (cause) {
      if (!signal.aborted) setError(describeError(cause))
    }
  }, { intervalMs: REFRESH_MS, active: isShown })
  const insert = useInsertIntoThread(repo)
  // A dismissal is written only once its undo has run out, when the view may show the next finding
  const isOpen = useIsMounted()
  const { actions, error: actionError, dialog } = useFindingActions({ repo, onFix: insert, onDismissed: () => { if (isOpen.current) onDismissed() }, readAgain: nothing, onReopened: () => { if (isOpen.current) onReopened() } })
  return (
    <FindingActionsContext value={actions}>
      <section aria-label="Finding" className={cn(LIBRARY_CLASS, "min-w-0 flex-col")}>
        <LibraryPageHead place={finding && `Finding ${finding.number} · ${finding.category}`} actions={finding && (closedReason !== "" ? <ReopenButton finding={finding} /> : <OpenFindingButtons finding={finding} />)} />
        <div className="min-h-0 flex-1 overflow-y-auto border-t border-divider/50 px-4 pb-10 pt-3 @2xl:px-6">
          <ErrorText>{actionError}</ErrorText>
          {error !== null && <ErrorText>{`Could not read the finding: ${error}`}</ErrorText>}
          {finding === undefined && error === null && <LoadingPlaceholder />}
          {finding && <FindingText repo={repo} finding={finding} closedReason={closedReason} />}
        </div>
      </section>
      {dialog}
    </FindingActionsContext>
  )
}

/** Writes into the composer of the thread in front, null without one that works in the repository of `repo`. */
function useInsertIntoThread(repo: string): ((text: string) => void) | null {
  const repositories = usePiRepositories()
  const thread = useStore(frontThread)
  if (thread === null) return null
  const repositoryOf = (cwd: string) => piSessionRepository({ cwd }, repositories)?.path ?? cwd
  return repositoryOf(thread.repo) === repositoryOf(repo) ? thread.insert : null
}

function FindingText({ repo, finding, closedReason }: { repo: string; finding: FindingDetails; closedReason: string }) {
  const { title, gain, complexity, explanation, explanationState, isOutdated, sightings, evidence, task, plan } = finding
  // The explainer rates reported ones too, but their impact ranks them
  const source = sourceOf(finding)
  const level = levelOf(source, finding)
  const facts = [
    source === "reported" && gain !== null && `${gain} gain`, complexity !== null && `${complexity} complexity`, sightings.length > 1 && `seen ${sightings.length} times`, isOutdated && "may be outdated",
    explanationState === "waiting" && "being explained", explanationState === "failed" && "could not be explained",
  ].filter(Boolean)
  const report = (
    <div className="flex min-w-0 flex-col gap-4">
      <LabelledText label="Problem" text={finding.problem} />
      <LabelledText label="Proposed change" text={finding.proposedChange} />
      <LabelledText label="Expected gain" text={finding.expectedGain} />
      <LabelledText label="Added complexity" text={finding.addedComplexity} />
    </div>
  )
  return (
    <article aria-label={title} className="mx-auto flex max-w-3xl flex-col gap-5">
      <header>
        <h1 className="break-words text-lg font-semibold @2xl:text-xl">{title}</h1>
        <p className="mt-1 text-xs text-ink-subtle">
          <span className={cn("font-medium", level.inkClass)}>{source === "explored" ? level.label : `${level.label} impact`}</span>{facts.map((fact) => ` · ${fact}`)}
        </p>
        {closedReason !== "" && <p className="mt-2 break-words text-sm text-ink-muted">{closedReason}</p>}
      </header>
      {explanation === null ? report : <ExplanationView explanation={explanation} />}
      {evidence.length > 0 && (
        <Labelled label="Evidence">
          <ul className="flex flex-col gap-1.5">
            {evidence.map((proof, index) => <li key={index} className="min-w-0"><EvidenceView repo={repo} evidence={proof} /></li>)}
          </ul>
        </Labelled>
      )}
      {explanation !== null && <Disclosure summary={<span>As reported</span>} contentClassName="pl-5 pt-1">{report}</Disclosure>}
      {(task !== "" || plan !== "") && <p className="text-xs text-ink-subtle">Reported in <span className="break-all font-mono text-ink-muted">{[plan, task].filter(Boolean).join(" / ")}</span></p>}
    </article>
  )
}

function ExplanationView({ explanation }: { explanation: Explanation }) {
  const { problem, impact, solutions, recommended, recommendation } = explanation
  // The recommended one first: it is the one to decide on
  const ordered = solutions.map((solution, index) => ({ ...solution, isRecommended: index === recommended })).sort((first, second) => Number(second.isRecommended) - Number(first.isRecommended))
  return <>
    <LaTeXMarkdown content={problem} />
    <Labelled label="Impact"><LaTeXMarkdown compact content={impact} /></Labelled>
    <Labelled label="Solutions">
      <ol className="flex flex-col gap-2">
        {ordered.map(({ title, effort, description, isRecommended }) => (
          <li key={title} className={cn(LIBRARY_CARD_CLASS, "min-w-0 px-3 py-2.5", isRecommended ? "bg-hover-strong" : "text-ink-muted")}>
            <p className="break-words text-sm font-medium">{title}</p>
            <p className="pb-1 text-xs text-ink-subtle">{`${effort} effort${isRecommended ? " · recommended" : ""}`}</p>
            <LaTeXMarkdown compact content={description} />
            {isRecommended && <LaTeXMarkdown compact content={recommendation} />}
          </li>
        ))}
      </ol>
    </Labelled>
  </>
}

function Labelled({ label, children }: { label: string; children: ReactNode }) {
  return (
    <section aria-label={label} className="min-w-0">
      <h2 className="pb-1.5 text-xs font-medium text-ink-subtle">{label}</h2>
      {children}
    </section>
  )
}

/** A text of the finding, nothing when it has none. */
function LabelledText({ label, text }: { label: string; text: string }) {
  return text === "" ? null : <Labelled label={label}><LaTeXMarkdown compact content={text} /></Labelled>
}

function EvidenceView({ repo, evidence }: { repo: string; evidence: FindingDetails["evidence"][number] }) {
  const repositories = usePiRepositories()
  const thread = useStore(frontThread)
  if ("file" in evidence) {
    const checkout = piSessionRepository({ cwd: repo }, repositories)?.path ?? repo
    const path = evidence.file.startsWith("/") ? evidence.file : `${checkout}/${evidence.file}`
    return (
      <button type="button" disabled={thread === null} onClick={() => thread?.openFile(path, evidence.line)}
        className="break-all rounded text-left font-mono text-xs text-ink-muted underline-offset-2 enabled:hover:text-ink enabled:hover:underline">
        {`${evidence.file}:${evidence.line}`}
      </button>
    )
  }
  return (
    <div className="pi-tool-call-standalone min-w-0 text-xs">
      <ShellCommand command={evidence.command} />
      {evidence.input && <Labelled label="Input"><PairedResult text={evidence.input} isEmpty={false} isError={false} keep="start" /></Labelled>}
      {evidence.output && <Labelled label="Output"><PairedResult text={evidence.output} isEmpty={false} isError={false} /></Labelled>}
    </div>
  )
}
