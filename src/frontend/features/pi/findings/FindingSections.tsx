// The sections of the Findings panel, drawn from one answer of the backend (contract findings-panel).
// - Never sorts: a heading stands wherever the next finding's value differs from the one before
// - A collapsed section shows its number from `refs`; its findings are null until it is asked for through `onOpenSections`
// - Every heading of open findings has a box that selects those below it, also while they are collapsed
"use client"

import type { ReactNode } from "react"
import { Disclosure } from "@/components/ui/Disclosure"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { StyledSelect } from "@/components/ui/StyledSelect"
import type { FindingHead, FindingRef, FindingSection, FindingsPanel, Level, PanelSection } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { Finding, FindingList } from "./Finding"
import { findingKey, SelectFindings } from "./FindingActions"

const HEADING_CLASS = "text-xs font-medium text-ink-muted"
const NESTED_LIST_CLASS = "flex min-w-0 flex-col gap-1 border-l border-divider/50 pl-2"

interface FindingGroup<T> {
  /** Unique also when a value comes back after another one. */
  key: string
  value: T
  findings: FindingHead[]
}

/** `findings` cut where `valueOf` changes, in their order. */
function consecutiveGroups<T extends string | null>(findings: readonly FindingHead[], valueOf: (finding: FindingHead) => T): FindingGroup<T>[] {
  const groups: FindingGroup<T>[] = []
  for (const finding of findings) {
    const value = valueOf(finding)
    const current = groups.at(-1)
    if (current?.value === value) {
      current.findings.push(finding)
      continue
    }
    const earlierCount = groups.filter((group) => group.value === value).length
    groups.push({ key: `${value} ${earlierCount}`, value, findings: [finding] })
  }
  return groups
}

/** A heading with the box that selects its `findings`; `name` says which ones. */
function GroupHeading({ findings, name, className, children }: { findings: readonly FindingRef[]; name: string; className?: string; children: ReactNode }) {
  return (
    <div className={cn("flex min-w-0 items-center gap-1.5", className)}>
      <SelectFindings findings={findings} label={`Select all ${name} findings`} />
      {children}
    </div>
  )
}

/** The open critical and high ones. One flat list, so a finding whose neighbours change stays open. */
export function ImportantFindings({ section }: { section: FindingSection }) {
  const findings = section.findings ?? []
  if (findings.length === 0) return null
  return (
    <ul aria-label="Reported findings" className="flex min-w-0 flex-col gap-1">
      {findings.map((finding, index) => (
        <li key={findingKey(finding)} className="min-w-0">
          {finding.impact !== findings[index - 1]?.impact && (
            <GroupHeading findings={findings.filter(({ impact }) => impact === finding.impact)} name={finding.impact} className={cn("pb-1", index > 0 && "pt-3")}>
              <h3 className={cn(HEADING_CLASS, "capitalize")}>{finding.impact}</h3>
            </GroupHeading>
          )}
          <Finding finding={finding} />
        </li>
      ))}
    </ul>
  )
}

/** A section behind one line with its number, nothing when it is empty; the medium one is open findings, the other closed ones. */
export function CollapsedFindings({ label, name, section, openSections, onOpenSections }: {
  label: string
  name: PanelSection
  section: FindingSection
  openSections: readonly PanelSection[]
  onOpenSections: (sections: readonly PanelSection[]) => void
}) {
  if (section.refs.length === 0) return null
  const setOpen = (isOpen: boolean) => {
    const others = openSections.filter((openSection) => openSection !== name)
    onOpenSections(isOpen ? [...others, name] : others)
  }
  const isClosed = name === "closedByExplainer"
  const disclosure = (
    <Disclosure
      className="min-w-0 flex-1"
      summary={<span>{label} <span className="tabular-nums text-ink-faint">{section.refs.length}</span></span>}
      defaultOpen={openSections.includes(name)}
      onOpenChange={setOpen}
      contentClassName="pl-2"
    >
      {section.findings === null ? <LoadingPlaceholder /> : <FindingList findings={section.findings} isClosed={isClosed} />}
    </Disclosure>
  )
  if (isClosed) return disclosure
  return (
    <div className="flex min-w-0 items-start gap-1.5">
      <SelectFindings findings={section.refs} label={`Select all ${name} findings`} className="mt-[7px]" />
      {disclosure}
    </div>
  )
}

/** The shown exploration's open findings: category, then gain, then complexity. */
export function ExploredFindings({ panel, onChoose }: { panel: FindingsPanel; onChoose: (exploration: string) => void }) {
  if (panel.exploration === null) return null
  const findings = panel.explored.findings ?? []
  return (
    <section aria-label="Exploration" className="flex min-w-0 flex-col gap-2">
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
        <h3 className={HEADING_CLASS}>Exploration</h3>
        {panel.explorations.length > 1 ? (
          <div className="min-w-0 flex-1 basis-32">
            <StyledSelect
              ariaLabel="Exploration" quiet value={panel.exploration} onChange={onChoose}
              options={panel.explorations.map((path) => ({ value: path, label: baseName(path) }))}
            />
          </div>
        ) : <span className="min-w-0 break-words text-xs text-ink-subtle">{baseName(panel.exploration)}</span>}
      </div>
      {findings.length === 0 && <p className="text-xs text-ink-faint">No open findings.</p>}
      {consecutiveGroups(findings, (finding) => finding.category).map((category) => (
        <section key={category.key} aria-label={category.value} className="min-w-0">
          <GroupHeading findings={category.findings} name={category.value} className="pb-1">
            <h4 className="min-w-0 break-words text-sm font-medium text-ink">{category.value}</h4>
          </GroupHeading>
          <ul className="flex min-w-0 flex-col gap-1">
            {consecutiveGroups(category.findings, gainLabel).map((gain) => <GainGroup key={gain.key} label={gain.value} findings={gain.findings} />)}
          </ul>
        </section>
      ))}
    </section>
  )
}

const UNRATED_LABEL = "Not rated"

const ratingLabel = (name: string, level: Level | null) => level === null ? `${name} not rated` : `${level[0].toUpperCase()}${level.slice(1)} ${name.toLowerCase()}`

const gainLabel = ({ gain, complexity }: FindingHead) => gain === null && complexity === null ? UNRATED_LABEL : ratingLabel("Gain", gain)

function GainGroup({ label, findings }: { label: string; findings: FindingHead[] }) {
  if (label === UNRATED_LABEL) return <Bullet label={label} findings={findings}><FindingList findings={findings} className={NESTED_LIST_CLASS} /></Bullet>
  return (
    <Bullet label={label} findings={findings}>
      <ul className={NESTED_LIST_CLASS}>
        {consecutiveGroups(findings, ({ complexity }) => ratingLabel("Complexity", complexity)).map((complexity) => (
          <Bullet key={complexity.key} label={complexity.value} findings={complexity.findings}><FindingList findings={complexity.findings} className={NESTED_LIST_CLASS} /></Bullet>
        ))}
      </ul>
    </Bullet>
  )
}

function Bullet({ label, findings, children }: { label: string; findings: readonly FindingRef[]; children: ReactNode }) {
  return (
    <li className="min-w-0 text-xs text-ink-subtle">
      <GroupHeading findings={findings} name={label} className="py-0.5"><span>{label}</span></GroupHeading>
      {children}
    </li>
  )
}

/** What became of the reported findings per category, collapsed. */
export function CategoryOverview({ categories }: { categories: FindingsPanel["categories"] }) {
  if (categories.length === 0) return null
  return (
    <Disclosure summary={<span>By category</span>} contentClassName="pl-5">
      <ul aria-label="Reported findings by category" className="flex min-w-0 flex-col gap-2 pb-1 pt-1 text-xs">
        {categories.map(({ category, reported, fixed, dismissed, notReal }) => {
          const isMostlyDiscarded = (dismissed + notReal) * 2 > reported
          return (
            <li key={category} className="min-w-0">
              <span className="block break-words text-ink">{category}</span>
              <span className="flex flex-wrap gap-x-3 tabular-nums text-ink-subtle">
                <span>{`${reported} reported`}</span>
                <span>{`${fixed} fixed`}</span>
                <span className={cn(isMostlyDiscarded && "font-medium text-warning")}>{`${dismissed} dismissed`}</span>
                <span className={cn(isMostlyDiscarded && "font-medium text-warning")}>{`${notReal} not real`}</span>
              </span>
            </li>
          )
        })}
      </ul>
    </Disclosure>
  )
}
