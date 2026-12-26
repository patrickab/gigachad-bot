// One finding of the Findings panel: its row, its explanation below it, and its details once opened.
// - The details are read when the row is opened, not again while it stays open; the panel's refresh only renews the head.
//   An open one that a dismissal, its undo or a reopening takes to another place is drawn open there, which reads them again
// - Open ones can be selected, fixed and dismissed, one the explainer closed (`isClosed`) reopened (`FindingActions.tsx`)
// - An explanation the head carries (critical and high reported ones) shows without opening, any other one with the details
// - `FindingsFolderContext` holds the folder the evidence's repository-relative files open in
"use client"

import { createContext, useCallback, useContext, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure } from "@/components/ui/Disclosure"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { PairedResult, ShellCommand } from "@/features/conversation/tools/DiffView"
import { useOpenFile } from "@/features/editor/FilePanel"
import { useLoaded } from "@/hooks/useLoaded"
import { readFindingDetails, type Explanation, type FindingDetails, type FindingHead } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"
import { findingKey, OpenFindingButtons, ReopenButton, SelectFindings, useUnfolded } from "./FindingActions"

type Evidence = FindingDetails["evidence"][number]

export interface FindingsFolder {
  /** The folder the findings are asked for with. */
  repo: string
  /** The repository's primary checkout, which the evidence's files are relative to. */
  checkout: string
}

export const FindingsFolderContext = createContext<FindingsFolder>({ repo: "", checkout: "" })

/** A row of several lines: the chevron stays at the first one. */
const FINDING_ROW_CLASS = "h-auto items-start py-1 text-sm [&>svg]:mt-1 [&>svg]:self-start"

export function FindingList({ findings, isClosed, className }: { findings: readonly FindingHead[]; isClosed?: boolean; className?: string }) {
  return (
    <ul className={cn("flex min-w-0 flex-col", className)}>
      {findings.map((finding) => <li key={findingKey(finding)} className="min-w-0"><Finding finding={finding} isClosed={isClosed} /></li>)}
    </ul>
  )
}

export function Finding({ finding, isClosed = false }: { finding: FindingHead; isClosed?: boolean }) {
  const unfolded = useUnfolded(finding)
  const marks = [
    finding.sightings > 1 && `seen ${finding.sightings} times`,
    finding.isOutdated && "may be outdated",
  ].filter(Boolean).join(" · ")
  const row = (
    <Disclosure
      {...unfolded}
      className="min-w-0 flex-1"
      summaryClassName={FINDING_ROW_CLASS}
      summary={(
        <span className="min-w-0 flex-1 break-words">
          <strong className="font-semibold tabular-nums text-ink">{finding.number}</strong>{" "}
          <span className="text-ink">{finding.title}</span>
          {finding.place !== "" && <span className="block break-all font-mono text-xs text-ink-subtle">{finding.place}</span>}
          {marks !== "" && <span className="block text-xs text-ink-subtle">{marks}</span>}
        </span>
      )}
      between={(
        <div className="pl-5">
          <HeadNote finding={finding} />
          <div className="-ml-1.5 flex gap-1 pb-1">{isClosed ? <ReopenButton finding={finding} /> : <OpenFindingButtons finding={finding} />}</div>
        </div>
      )}
      contentClassName="pb-2 pl-5 pt-1"
    >
      <Details finding={finding} />
    </Disclosure>
  )
  if (isClosed) return row
  return (
    <div className="flex min-w-0 items-start gap-1.5">
      <SelectFindings findings={[finding]} label={`Select finding ${finding.number}`} className="mt-1.5" />
      {row}
    </div>
  )
}

/** What shows below the row without opening it: the explanation or why there is none, and why the explainer closed the finding. */
function HeadNote({ finding }: { finding: FindingHead }) {
  if (finding.closedReason !== "") return <p className="break-words pb-1 text-xs text-ink-muted">{finding.closedReason}</p>
  if (finding.explanation !== null) return <ExplanationView explanation={finding.explanation} />
  if (finding.explanationState === "waiting") return <p className="pb-1 text-xs text-ink-faint">Being explained…</p>
  if (finding.explanationState === "failed") return <p className="pb-1 text-xs text-ink-faint">Could not be explained.</p>
  return null
}

function ExplanationView({ explanation }: { explanation: Explanation }) {
  return (
    <div className="flex min-w-0 flex-col gap-2 pb-2">
      <LaTeXMarkdown compact content={explanation.problem} />
      <Labelled label="Impact"><LaTeXMarkdown compact content={explanation.impact} /></Labelled>
      <Labelled label="Solutions">
        <ol className="flex flex-col gap-1.5">
          {explanation.solutions.map((solution, index) => {
            const isRecommended = index === explanation.recommended
            return (
              <li key={index} className="min-w-0 border-l-2 border-divider pl-2 text-xs data-[recommended]:border-ink-muted" data-recommended={isRecommended || undefined}>
                <p className="break-words font-medium text-ink">{solution.title}</p>
                <p className="text-ink-subtle">{`${solution.effort} effort${isRecommended ? " · recommended" : ""}`}</p>
                <LaTeXMarkdown compact content={solution.description} />
                {isRecommended && <LaTeXMarkdown compact content={explanation.recommendation} />}
              </li>
            )
          })}
        </ol>
      </Labelled>
    </div>
  )
}

function Labelled({ label, children }: { label: string; children: ReactNode }) {
  return (
    <section aria-label={label} className="min-w-0">
      <h5 className="text-xs text-ink-subtle">{label}</h5>
      {children}
    </section>
  )
}

/** A text of the finding, nothing when it has none. */
function LabelledText({ label, text }: { label: string; text: string }) {
  return text === "" ? null : <Labelled label={label}><LaTeXMarkdown compact content={text} /></Labelled>
}

function Details({ finding }: { finding: FindingHead }) {
  const { repo } = useContext(FindingsFolderContext)
  const { exploration, id } = finding
  const load = useCallback(async (findingId: string) => {
    const [details] = await readFindingDetails(repo, [{ exploration, id: findingId }])
    return details
  }, [repo, exploration])
  const { value: details, error } = useLoaded(id, load)
  if (error !== null) return <ErrorText>{`Could not read the finding: ${describeError(error)}`}</ErrorText>
  if (details === undefined) return <LoadingPlaceholder />

  const unshownExplanation = finding.explanation === null ? details.explanation : null
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <LabelledText label="Problem" text={details.problem} />
      {details.evidence.length > 0 && (
        <Labelled label="Evidence">
          <ul className="flex flex-col gap-1">
            {details.evidence.map((evidence, index) => <li key={index} className="min-w-0"><EvidenceView evidence={evidence} /></li>)}
          </ul>
        </Labelled>
      )}
      <LabelledText label="Proposed change" text={details.proposedChange} />
      <LabelledText label="Expected gain" text={details.expectedGain} />
      <LabelledText label="Added complexity" text={details.addedComplexity} />
      {unshownExplanation !== null && <Labelled label="Explanation"><ExplanationView explanation={unshownExplanation} /></Labelled>}
      <Origin label="Task" id={details.task} />
      <Origin label="Plan" id={details.plan} />
    </div>
  )
}

/** Where in the agent factory the finding was reported, nothing for one from outside it. */
function Origin({ label, id }: { label: string; id: string }) {
  return id === "" ? null : <p className="text-xs text-ink-subtle">{label} <span className="break-all font-mono text-ink-muted">{id}</span></p>
}

function EvidenceView({ evidence }: { evidence: Evidence }) {
  const { checkout } = useContext(FindingsFolderContext)
  const openFile = useOpenFile()
  if ("file" in evidence) {
    const path = evidence.file.startsWith("/") ? evidence.file : `${checkout}/${evidence.file}`
    return (
      <button
        type="button"
        onClick={() => openFile(path, evidence.line)}
        className="break-all rounded text-left font-mono text-xs text-ink-muted underline-offset-2 hover:text-ink hover:underline focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
      >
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
