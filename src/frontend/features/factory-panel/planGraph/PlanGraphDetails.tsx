// What the details panel of the plan graph says about the selected card, and what the owner can do there: everything the card
// leaves out in full, his open decisions, the links in both directions, and for a plan the changes the factory allows now.
// - The panel itself (box, close button, Escape, focus) is the shared DiagramDetails, mounted by ./PlanGraph, which keys the
//   details by node id and holds each plan's `PlanChangeState`: its lock, refusal and new link outlive the details
// - `node.actions` alone decides what is offered, the factory alone judges a change: a refusal is shown as given
// - The shown links are always those of `work`, never a local copy, so a refused change has nothing to undo
// - A change of links sends the whole stored list (contract plan-links), built from `node.after`
// - `work` leaves a link to a deleted plan out, so it has no row to remove; sending the shown links again drops it. A stuck plan
//   offers that whatever holds it, since only `why` names the cause and it is text for the owner
// - A plan waiting for approval gets no decision row: `PlanActions` answers it, and the row could only open the plan too
// - Escape closes the plan picker (by itself), then the new link, then reaches the panel; in an answer field it drops the text first
// - A node is named by `nodeLook`, as on its card; one stuck only behind others links to the blocked nodes that hold it up
// - A figure nobody knows reads "unknown", never 0 and never left out
// Works with ./planGraphModel (facts, links, candidates, words of a state), ../AgentLine and components/ui/CommandPicker.
"use client"

import { useId, useState, type FormEvent, type KeyboardEvent, type ReactElement, type ReactNode, type Ref } from "react"
import { Archive, ArchiveRestore, Check, Circle, Plus, X } from "lucide-react"
import { CommandPicker, type PickerGroup } from "@/components/ui/CommandPicker"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { usePillPopover, type PillPopoverState } from "@/components/ui/PillPopover"
import { formatCost, formatDuration } from "@/lib/domain/factory"
import { cn } from "@/lib/utils"
import type { WorkGraph, WorkKind, WorkLink, WorkNode } from "agent-factory/answers"
import { AgentLine } from "../AgentLine"
import { useAgentWindow } from "../agentWindow"
import type { DecisionItem } from "../decideInbox"
import {
  blockersOf, builtLabel, capitalized, linkCandidates, linkLines, nodeLook, relationsOf, roleLabels, shortTitle,
  type GraphRelation, type NodeFacts, type NodeIssue, type StateLook, type StateTone, type WorkAgent,
} from "./planGraphModel"
import { StateDot } from "./StateDot"

export interface PlanChanges { approved?: "yes" | "no"; after?: string[]; parked?: "yes" | "no" }

/** A plan picked to be linked, not sent yet. */
export interface NewLinkDraft { id: string; reason: string }

/** Where the changes of one plan stand. */
export interface PlanChangeState {
  /** Locks every control that changes the plan. */
  isChanging: boolean
  /** The factory's refusal of the last change, until the next one starts. */
  refusal: string | null
  newLink: NewLinkDraft | null
}

export const KIND_LABELS: Record<WorkKind, string> = { plan: "Plan", wave: "Wave", task: "Task" }
/** What a node's progress counts; a task has none. */
const PART_LABELS: Record<WorkKind, string> = { plan: "specifications", wave: "tasks", task: "parts" }

/** A longer list starts with this many rows, the rest is shown on demand. */
const FIRST_ROW_COUNT = 5

const FOCUS_CLASS = "focus-visible:outline focus-visible:outline-1 focus-visible:-outline-offset-1 focus-visible:outline-ink-muted"
const BUTTON_CLASS = cn("h-7 shrink-0 rounded-md px-2 text-xs text-ink-muted ring-1 ring-inset ring-ink-muted/40 transition-colors hover:bg-hover hover:text-ink disabled:pointer-events-none disabled:opacity-40 pointer-coarse:h-11 pointer-coarse:px-3", FOCUS_CLASS)
/** In the panel's header a finger-sized outline would fill the whole row, so there the words stand alone. */
const HEADER_BUTTON_CLASS = cn(BUTTON_CLASS, "pointer-coarse:text-ink pointer-coarse:ring-0")
/** Gives the buttons of rows made for a denser list the size of a press target. */
const ROW_TARGETS_CLASS = "[&_button]:min-h-7 pointer-coarse:[&_button]:min-h-11"
/** The same for the fields that answer a decision, whose text stays centred in its one line. */
const ANSWER_FIELDS_CLASS = "[&_textarea]:min-h-7 [&_textarea]:py-1.5 pointer-coarse:[&_textarea]:min-h-11 pointer-coarse:[&_textarea]:py-3"
const READABLE_TEXT_CLASS = "whitespace-pre-wrap break-words"

interface PlanActionsProps {
  node: WorkNode
  isChanging: boolean
  onChange: (changes: PlanChanges) => void
  /** Opens the plan's document or the node's agent window; null when it has none to open. */
  openDetails: (() => void) | null
}

/** What can be done with the selected node as a whole; its links are changed where they are listed. */
export function PlanActions({ node, isChanging, onChange, openDetails }: PlanActionsProps): ReactElement {
  return (
    <>
      {node.actions.map((action) => <PlanAction key={action} action={action} isDisabled={isChanging} onChange={onChange} />)}
      {openDetails && (
        <button type="button" aria-label={`Open ${KIND_LABELS[node.kind].toLowerCase()}`} onClick={openDetails} className={HEADER_BUTTON_CLASS}>Open</button>
      )}
    </>
  )
}

/** One entry of the plan's `actions`; `edit_links` has its controls at the links, an action of a newer factory is only named. */
function PlanAction({ action, isDisabled, onChange }: { action: string; isDisabled: boolean; onChange: (changes: PlanChanges) => void }) {
  switch (action) {
    case "approve":
      return <button type="button" disabled={isDisabled} onClick={() => onChange({ approved: "yes" })} className={HEADER_BUTTON_CLASS}>Approve</button>
    case "withdraw":
      return <button type="button" aria-label="Withdraw approval" disabled={isDisabled} onClick={() => onChange({ approved: "no" })} className={HEADER_BUTTON_CLASS}>Withdraw</button>
    case "park":
    case "unpark": {
      const isUnpark = action === "unpark"
      const Icon = isUnpark ? ArchiveRestore : Archive
      return (
        <button type="button" disabled={isDisabled} onClick={() => onChange({ parked: isUnpark ? "no" : "yes" })} className={cn(HEADER_BUTTON_CLASS, "flex items-center gap-1")}>
          <Icon aria-hidden className="size-3.5" />{isUnpark ? "Unpark" : "Park"}
        </button>
      )
    }
    case "edit_links":
      return null
    default:
      return <span className="text-xs text-ink-subtle">{action}</span>
  }
}

interface PlanGraphDetailsProps {
  work: WorkGraph
  node: WorkNode
  /** What is known of each node beside `work`; a node may be missing. */
  factsById: ReadonlyMap<string, NodeFacts>
  nowMs: number
  onSelect: (id: string) => void
  renderDecisions: (items: readonly DecisionItem[]) => ReactNode
  changeState: PlanChangeState
  /** Runs one change of the plan at a time: true once the factory accepted it. */
  change: (changes: PlanChanges) => Promise<boolean>
  onNewLinkChange: (newLink: NewLinkDraft | null) => void
  /** Focusable, to keep the focus in the panel when a pressed control gets disabled. */
  ref?: Ref<HTMLDivElement>
}

/** The selected node's details, most pressing first. */
export function PlanGraphDetails({
  work, node, factsById, nowMs, onSelect, renderDecisions, changeState, change, onNewLinkChange, ref,
}: PlanGraphDetailsProps): ReactElement {
  const facts = factsById.get(node.id)
  const { refusal } = changeState
  const decisions = (facts?.decisions ?? []).filter(({ kind }) => kind !== "planApproval")
  const blockers = blockersOf(work, node, factsById)
  const issuesBelow = (facts?.issues ?? []).filter((issue) => issue.node.id !== node.id)
  return (
    <div ref={ref} tabIndex={-1} className="flex min-w-0 flex-col gap-4 text-xs leading-5 text-ink-muted outline-none">
      <div className="flex min-w-0 flex-col gap-1">
        <h3 className={cn(READABLE_TEXT_CLASS, "text-sm font-medium text-ink")}>{node.title}</h3>
        <StateLine look={nodeLook(node, factsById)} />
        {blockers.length > 0 && (
          <ShortList label="Held up by" items={blockers} keyOf={(blocker) => blocker.id}
            renderItem={(blocker) => <IssueLink issue={{ node: blocker, kind: "blocked" }} onSelect={onSelect} />} />
        )}
        {node.why !== null && <p className={READABLE_TEXT_CLASS}>{capitalized(node.why)}</p>}
      </div>
      {refusal !== null && <div ref={revealOnMount}><ErrorText className={READABLE_TEXT_CLASS}>{refusal}</ErrorText></div>}
      {decisions.length > 0 && (
        <Section title="Your decisions">
          <div tabIndex={-1} onKeyDownCapture={keepFocusOnEscape} className={cn(ROW_TARGETS_CLASS, ANSWER_FIELDS_CLASS, "outline-none")}>
            {renderDecisions(decisions)}
          </div>
        </Section>
      )}
      {issuesBelow.length > 0 && (
        <Section title="Held up inside">
          <ShortList label="Held up inside" items={issuesBelow} keyOf={(issue) => `${issue.kind} ${issue.node.id}`}
            renderItem={(issue) => <IssueLink issue={issue} onSelect={onSelect} />} />
        </Section>
      )}
      <Progress node={node} factsById={factsById} onSelect={onSelect} />
      <Figures node={node} facts={facts} nowMs={nowMs} />
      <Links work={work} node={node} factsById={factsById} onSelect={onSelect} changeState={changeState} change={change} onNewLinkChange={onNewLinkChange} />
      <Agents agents={facts?.agents ?? []} />
    </div>
  )
}

/** An answer field gives its focus away on Escape: holds it in the panel, so that the next Escape closes that. */
function keepFocusOnEscape({ key, currentTarget }: KeyboardEvent<HTMLElement>) {
  if (key !== "Escape") return
  requestAnimationFrame(() => {
    if (document.activeElement === document.body) currentTarget.focus({ preventScroll: true })
  })
}

/** Brings what a control caused into view: in a long panel it can lie outside the scrolled part. */
function revealOnMount(element: HTMLElement | null) {
  element?.scrollIntoView?.({ block: "nearest" })
}

function StateLine({ look: { label, tone } }: { look: StateLook }) {
  return (
    <p className="flex min-w-0 items-center gap-1.5 text-ink">
      <StateDot tone={tone} />
      <span className="min-w-0 break-words">{label}</span>
    </p>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="min-w-0">
      <h4 className="text-ink-subtle">{title}</h4>
      {children}
    </section>
  )
}

/** A list whose first rows show at once and the others on demand; the caller puts what matters first. */
function ShortList<Item>({ label, items, keyOf, renderItem }: {
  label: string
  items: readonly Item[]
  keyOf: (item: Item) => string
  renderItem: (item: Item) => ReactNode
}) {
  const [isWhole, setIsWhole] = useState(false)
  const restCount = items.length - FIRST_ROW_COUNT
  const shownItems = isWhole ? items : items.slice(0, FIRST_ROW_COUNT)
  return (
    <>
      <ul aria-label={label} className="flex min-w-0 flex-col">
        {shownItems.map((item) => <li key={keyOf(item)} className="min-w-0">{renderItem(item)}</li>)}
      </ul>
      {restCount > 0 && (
        <button type="button" aria-expanded={isWhole} onClick={() => setIsWhole(!isWhole)}
          className={cn("-mx-2 min-h-7 rounded-md px-2 text-ink-subtle transition-colors hover:bg-hover hover:text-ink pointer-coarse:min-h-11", FOCUS_CLASS)}>
          {isWhole ? "Show fewer" : `Show ${restCount} more`}
        </button>
      )}
    </>
  )
}

/** Leads to another card; its padding hangs outside the text column, so marks line up with the text around them. */
function NodeLink({ node, mark, note = null, onSelect }: {
  node: WorkNode
  mark: ReactNode
  note?: string | null
  onSelect: (id: string) => void
}) {
  return (
    <button type="button" onClick={() => onSelect(node.id)}
      className={cn("-mx-2 flex min-h-7 w-[calc(100%+1rem)] min-w-0 items-start gap-2 rounded-md px-2 py-1 text-left transition-colors hover:bg-hover pointer-coarse:min-h-11 pointer-coarse:py-3", FOCUS_CLASS)}>
      <span className="flex h-5 w-3 shrink-0 items-center justify-center">{mark}</span>
      <span className="min-w-0 flex-1 break-words text-ink">
        {shortTitle(node)}
        {note !== null && <span className="block text-ink-subtle">{note}</span>}
      </span>
    </button>
  )
}

const joinedNote = (...parts: (string | null)[]): string | null => parts.filter(Boolean).join(" · ") || null

const ISSUE_LOOKS: Record<NodeIssue["kind"], { label: string; tone: StateTone }> = {
  decision: { label: "Needs your decision", tone: "owner" },
  blocked: { label: "Blocked", tone: "blocked" },
}

function IssueLink({ issue: { node, kind }, onSelect }: { issue: NodeIssue; onSelect: (id: string) => void }) {
  const { label, tone } = ISSUE_LOOKS[kind]
  const reason = kind === "blocked" ? node.why : null
  return <NodeLink node={node} mark={<StateDot tone={tone} />} note={joinedNote(label, reason)} onSelect={onSelect} />
}

/** How far the node is and which of its parts run now; nothing for a node without parts. */
function Progress({ node, factsById, onSelect }: Pick<PlanGraphDetailsProps, "node" | "factsById" | "onSelect">) {
  const facts = factsById.get(node.id)
  const runningParts = facts?.runningParts ?? []
  const doneShare = facts?.doneShare ?? null
  const built = builtLabel(node, facts)
  if (!node.progress && runningParts.length === 0) return null
  return (
    <Section title="Progress">
      {node.progress && (
        <p className="tabular-nums text-ink">
          {/* The card's figure first: it counts the tasks of running waves too, so it runs ahead of the finished specifications */}
          {built !== null && `${built} built · `}
          <span className={cn(built !== null && "text-ink-subtle")}>{node.progress.done} of {node.progress.total} {PART_LABELS[node.kind]} finished</span>
        </p>
      )}
      {doneShare !== null && (
        <div aria-hidden className="my-1 h-1 overflow-hidden rounded-full bg-hover">
          <div className="h-full rounded-full bg-diff-added" style={{ width: `${doneShare * 100}%` }} />
        </div>
      )}
      {runningParts.length > 0 && (
        <ShortList label="Running now" items={runningParts} keyOf={(part) => part.id}
          renderItem={(part) => {
            const { label, tone } = nodeLook(part, factsById)
            return <NodeLink node={part} mark={<StateDot tone={tone} />} note={tone === "running" ? factsById.get(part.id)?.phase : label} onSelect={onSelect} />
          }} />
      )}
    </Section>
  )
}

const UNKNOWN = "unknown"

function Figures({ node, facts, nowMs }: { node: WorkNode; facts: NodeFacts | undefined; nowMs: number }) {
  const cost = facts?.cost ?? null
  const figures = [
    { label: "Agents at work", value: facts ? agentsAtWork(facts) : UNKNOWN },
    { label: "Run time", value: runTime(node, facts, nowMs) },
    { label: "Cost", value: cost === null ? UNKNOWN : formatCost(cost) },
  ]
  return (
    <dl className="grid min-w-0 grid-cols-[auto_minmax(0,1fr)] gap-x-4">
      {figures.map(({ label, value }) => (
        <div key={label} className="contents">
          <dt className="text-ink-subtle">{label}</dt>
          <dd className={cn("break-words tabular-nums", value === UNKNOWN ? "text-ink-subtle" : "text-ink")}>{value}</dd>
        </div>
      ))}
    </dl>
  )
}

/** `2 coders, 1 reviewer`. */
function agentsAtWork({ agentCount, activeRoles }: NodeFacts): string {
  if (agentCount === 0) return "none"
  const namedCount = [...activeRoles.values()].reduce((sum, count) => sum + count, 0)
  const parts = roleLabels(activeRoles)
  if (agentCount > namedCount) parts.push(namedCount === 0 ? `${agentCount} of unknown job` : `${agentCount - namedCount} more of unknown job`)
  return parts.join(", ")
}

function runTime({ state }: WorkNode, facts: NodeFacts | undefined, nowMs: number): string {
  const startedAtMs = facts?.startedAtMs ?? null
  const isEnded = state === "done" || state === "cancelled"
  const endedAtMs = isEnded ? facts?.endedAtMs ?? null : nowMs
  if (startedAtMs !== null && endedAtMs !== null) return formatDuration(endedAtMs - startedAtMs)
  const isBeforeStart = state === "draft" || state === "parked" || state === "waiting" || state === "ready"
  return isBeforeStart ? "not started" : UNKNOWN
}

/** The node's own agents, each opening its window; nothing without a window host. */
function Agents({ agents }: { agents: readonly WorkAgent[] }) {
  const openAgentWindow = useAgentWindow()
  if (openAgentWindow === null) return null
  const groups = [
    { title: "Working on it", agents: agents.filter(({ endedAtMs }) => endedAtMs === null) },
    { title: "Worked on it", agents: agents.filter(({ endedAtMs }) => endedAtMs !== null) },
  ]
  return groups.filter((group) => group.agents.length > 0).map((group) => (
    <Section key={group.title} title={group.title}>
      <div className={cn("-mx-1.5 [&_button]:items-center", ROW_TARGETS_CLASS)}>
        <ShortList label={group.title} items={group.agents} keyOf={({ handle }) => handle}
          // Without the tokens, which would leave no room for the name; the agent's window has them
          renderItem={({ handle, role, name, tier, cost }) => (
            <AgentLine role={role} name={name} tier={tier} tokens={null} cost={cost} onOpen={() => openAgentWindow(handle)} />
          )} />
      </div>
    </Section>
  ))
}

/** What the node waits for and what needs it, each a link to its card; the plan's own links are changed here. */
function Links({ work, node, factsById, onSelect, changeState: { isChanging, newLink }, change, onNewLinkChange }: Pick<PlanGraphDetailsProps,
  "work" | "node" | "factsById" | "onSelect" | "changeState" | "change" | "onNewLinkChange">) {
  const picker = usePillPopover()
  const { waitsFor, neededBy } = relationsOf(work, node.id)
  const canEditLinks = node.actions.includes("edit_links")
  const mayHoldDeletedLinks = canEditLinks && node.state === "stuck"
  const changeLinks = (links: Pick<WorkLink, "id" | "reason">[]) => change({ after: linkLines(links) })

  const closeNewLink = () => {
    onNewLinkChange(null)
    picker.triggerRef.current?.focus()
  }
  const addLink = async (link: NewLinkDraft) => {
    if (await changeLinks([...node.after, link])) closeNewLink()
  }
  const removeLink = async (id: string) => {
    if (await changeLinks(node.after.filter((link) => link.id !== id))) picker.triggerRef.current?.focus()
  }
  const handleKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Escape" || picker.open || newLink === null) return
    event.preventDefault()
    event.stopPropagation()
    closeNewLink()
  }

  return (
    <div onKeyDown={handleKeyDown} className="flex min-w-0 flex-col gap-4 empty:hidden">
      {(waitsFor.length > 0 || canEditLinks) && (
        <Section title="Waits for">
          {waitsFor.length > 0 && (
            <Relations label="Waits for" relations={waitsFor} factsById={factsById} onSelect={onSelect}
              onRemove={canEditLinks ? (id) => void removeLink(id) : null} isDisabled={isChanging} />
          )}
          {mayHoldDeletedLinks && (
            <button type="button" disabled={isChanging} onClick={() => void changeLinks(node.after)} className={cn(BUTTON_CLASS, "my-1 block")}>
              Drop links to deleted plans
            </button>
          )}
          {canEditLinks && (
            <LinkAdder candidates={linkCandidates(work, node.id)} picker={picker} newLink={newLink} onChange={onNewLinkChange}
              onAdd={(link) => void addLink(link)} onCancel={closeNewLink} isDisabled={isChanging} />
          )}
        </Section>
      )}
      {neededBy.length > 0 && (
        <Section title="Needed by"><Relations label="Needed by" relations={neededBy} factsById={factsById} onSelect={onSelect} /></Section>
      )}
    </div>
  )
}

/** One direction of the node's links, the open ones first. */
function Relations({ label, relations, factsById, onSelect, onRemove = null, isDisabled = false }: {
  label: string
  relations: GraphRelation[]
  factsById: ReadonlyMap<string, NodeFacts>
  onSelect: (id: string) => void
  /** null: the links cannot be changed here. */
  onRemove?: ((id: string) => void) | null
  isDisabled?: boolean
}) {
  const openFirst = relations.toSorted((a, b) => Number(a.fulfilled) - Number(b.fulfilled))
  return (
    <ShortList label={label} items={openFirst} keyOf={({ node }) => node.id} renderItem={({ node, reason, fulfilled }) => (
      <div className="flex min-w-0 items-start gap-1">
        <div className="min-w-0 flex-1">
          <NodeLink node={node} mark={<FulfilmentMark isFulfilled={fulfilled} />} onSelect={onSelect}
            note={joinedNote(fulfilled ? null : nodeLook(node, factsById).label, reason)} />
        </div>
        {onRemove && (
          <IconButton icon={X} label={`Remove link to ${node.title}`} disabled={isDisabled} onClick={() => onRemove(node.id)}
            className="ml-2 pointer-coarse:h-11 pointer-coarse:w-11" />
        )}
      </div>
    )} />
  )
}

function FulfilmentMark({ isFulfilled }: { isFulfilled: boolean }) {
  const Icon = isFulfilled ? Check : Circle
  return (
    <span role="img" aria-label={isFulfilled ? "Fulfilled" : "Not fulfilled"}>
      <Icon aria-hidden className={isFulfilled ? "h-3 w-3 text-diff-added" : "h-2 w-2 text-ink-faint"} />
    </span>
  )
}

/** The plans not finished first: a link to a finished one holds nothing back, and most plans are finished. */
function candidateGroups(candidates: WorkNode[]): PickerGroup<WorkNode>[] {
  const isFinished = (plan: WorkNode) => plan.state === "done"
  return [
    { key: "unfinished", label: "Not finished", items: candidates.filter((plan) => !isFinished(plan)) },
    { key: "finished", label: "Finished", items: candidates.filter(isFinished) },
  ]
}

/** Picks one of the possible plans, then takes an optional reason for the link to it. */
function LinkAdder({ candidates, picker, newLink, onChange, onAdd, onCancel, isDisabled }: {
  candidates: WorkNode[]
  picker: PillPopoverState
  newLink: NewLinkDraft | null
  onChange: (newLink: NewLinkDraft) => void
  onAdd: (newLink: NewLinkDraft) => void
  onCancel: () => void
  isDisabled: boolean
}) {
  const [placement, setPlacement] = useState<"above" | "below">("above")
  /** False for a link left open earlier: coming back to its plan must not move the focus and the view to it. */
  const [isPickedNow, setIsPickedNow] = useState(false)
  /** Opens the list on the trigger's roomier side: the trigger scrolls with the panel to any height of the window. */
  const show = () => {
    const triggerTop = picker.triggerRef.current?.getBoundingClientRect().top ?? 0
    setPlacement(triggerTop > window.innerHeight / 2 ? "above" : "below")
    picker.show()
  }
  const pick = (plan: WorkNode) => {
    setIsPickedNow(true)
    onChange({ id: plan.id, reason: "" })
    return true
  }
  // A re-read can take the picked plan out of the possible ones
  const pickedPlan = candidates.find((plan) => plan.id === newLink?.id)
  return (
    <div className="flex min-w-0 flex-col items-start gap-1.5">
      <CommandPicker<WorkNode>
        popover={{ ...picker, show }}
        placement={placement}
        triggerLabel="Add link"
        triggerContent={<><Plus aria-hidden className="h-3 w-3 shrink-0" />Add link</>}
        triggerClassName={cn("-mx-2 gap-2 rounded-md px-2 pointer-coarse:h-11", FOCUS_CLASS)}
        label="Plans"
        groups={candidateGroups(candidates)}
        itemKey={(plan) => plan.id}
        searchPlaceholder="Search plans"
        searchText={(plan) => plan.title}
        renderItem={(plan) => <span className="min-w-0 flex-1 break-words">{plan.title}</span>}
        emptyText="No plan to link"
        onPick={pick}
        // From the trigger to the window's edge at most: the panel lies at the window's right
        panelClassName="right-2 max-h-[40vh] w-auto max-w-96"
      />
      {newLink && pickedPlan && (
        <NewLink key={pickedPlan.id} plan={pickedPlan} reason={newLink.reason} isPickedNow={isPickedNow} isDisabled={isDisabled}
          onReasonChange={(reason) => onChange({ ...newLink, reason })} onAdd={() => onAdd(newLink)} onCancel={onCancel} />
      )}
    </div>
  )
}

function NewLink({ plan, reason, isPickedNow, isDisabled, onReasonChange, onAdd, onCancel }: {
  plan: WorkNode
  reason: string
  /** Brings the form into view and the focus into it. */
  isPickedNow: boolean
  isDisabled: boolean
  onReasonChange: (reason: string) => void
  onAdd: () => void
  onCancel: () => void
}) {
  const titleId = useId()
  const submit = (event: FormEvent) => {
    event.preventDefault()
    onAdd()
  }
  return (
    <form ref={isPickedNow ? revealOnMount : undefined} aria-label="New link" aria-describedby={titleId} onSubmit={submit}
      className="flex w-full min-w-0 flex-col gap-1.5">
      <p id={titleId} className="break-words text-ink">{plan.title}</p>
      <input autoFocus={isPickedNow} aria-label="Reason" placeholder="Reason" value={reason} readOnly={isDisabled}
        onChange={(event) => onReasonChange(event.target.value)}
        className="h-7 w-full min-w-0 rounded-md bg-surface-elevated px-2 text-ink outline-none ring-1 ring-inset ring-ink-muted/40 placeholder:text-ink-faint focus:ring-ink-muted/70 pointer-coarse:h-11" />
      <div className="flex gap-1.5">
        <button type="submit" disabled={isDisabled} className={BUTTON_CLASS}>Add</button>
        <button type="button" disabled={isDisabled} onClick={onCancel} className={BUTTON_CLASS}>Cancel</button>
      </div>
    </form>
  )
}
