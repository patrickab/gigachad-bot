// The cards of a conversation's turns: header, preview, question and answer regions, and their actions such as copy and fork.
import { Children, type CSSProperties, type ReactNode, type Ref } from "react"
import { ChevronDown, ChevronRight, GitFork, Wrench } from "lucide-react"
import { CopyFailedAlert } from "./CopyFailedAlert.tsx"
import { copyText } from "./copyText.ts"
import { COPY_ICONS, useActionFeedback } from "./useActionFeedback.ts"

const ACTION_SIZE_PX = 22
const ACTION_GAP_PX = 4
const ACTION_END_GUTTER_PX = 12

export type TurnRole = "question" | "answer"

export interface TurnPreviewTool {
  key: string
  label: string
  /** Defaults to a wrench. */
  icon?: ReactNode
}

/** Card around one question and its answer. Needs `turn.css`. */
export function TurnCard({ expanded, focused, ref, children }: {
  expanded: boolean
  /** Keyboard focus is on this turn. */
  focused?: boolean
  ref?: Ref<HTMLDivElement>
  children: ReactNode
}) {
  return (
    <div ref={ref} className="gc-turn" data-expanded={expanded} data-focused={focused || undefined}>
      {children}
    </div>
  )
}

/** Header of a collapsed turn, a click expands it. */
export function TurnHeader({ label, icon, onExpand, ref }: { label: string; /** Marks a question that is no typed prompt. */ icon?: ReactNode; onExpand: () => void; ref?: Ref<HTMLButtonElement> }) {
  return (
    <button type="button" ref={ref} className="gc-turn-header" aria-expanded={false} onClick={onExpand}>
      {icon && <span className="gc-turn-icon">{icon}</span>}
      <span className="gc-turn-label">{label}</span>
      <ChevronRight className="gc-turn-chevron" size={16} aria-hidden="true" />
    </button>
  )
}

/** Collapsed answer: one row per tool, then the answer in a scrollable surface. A click in it does not expand the card. */
export function TurnPreview({ tools, children }: { tools: TurnPreviewTool[]; children?: ReactNode }) {
  if (tools.length === 0 && !children) return null
  return (
    <div className="gc-turn-preview">
      {tools.length > 0 && (
        <ul className="gc-turn-tools" aria-label="Tools used">
          {tools.map((tool) => (
            <li key={tool.key} className="gc-turn-tool">
              {tool.icon ?? <Wrench size={14} aria-hidden="true" />}
              <span>{tool.label}</span>
            </li>
          ))}
        </ul>
      )}
      {children && (
        <div className="gc-turn-surface">
          <div className="gc-turn-preview-scroll" role="region" aria-label="Answer preview" tabIndex={0}>{children}</div>
        </div>
      )}
    </div>
  )
}

/** Inset surface inside an expanded card: the answer, or a tool call. */
export function TurnSurface({ children }: { children: ReactNode }) {
  return <div className="gc-turn-surface">{children}</div>
}

/** Content and hover actions for one side of a turn. */
export function TurnRegion({ role, tail = "text", actions, onCollapse, icon, children }: {
  role: TurnRole
  /** What the content ends in. With "text" the last line of a paragraph also holds the actions. */
  tail?: "text" | "activity"
  actions?: ReactNode
  onCollapse?: () => void
  /** Marks a question that is no typed prompt. */
  icon?: ReactNode
  children: ReactNode
}) {
  const actionCount = Children.toArray(actions).length
  const isQuestion = role === "question"
  const actionSpace = actionCount * ACTION_SIZE_PX + Math.max(0, actionCount - 1) * ACTION_GAP_PX + ACTION_END_GUTTER_PX
  const actionRow = actionCount > 0 && (
    <div className="gc-turn-actions" role="group" aria-label={isQuestion ? "Question actions" : "Answer actions"}>
      {actions}
    </div>
  )
  return (
    <div className="gc-turn-region" data-role={role}>
      {onCollapse && <span className="gc-turn-collapse-strip" aria-hidden="true" onClick={onCollapse} />}
      {icon && <span className="gc-turn-icon">{icon}</span>}
      <div className="gc-turn-body" data-tail={tail} style={{ "--gc-turn-actions-space": `${actionSpace}px` } as CSSProperties}>
        <div className="gc-turn-content">{children}</div>
        {!isQuestion && actionRow}
      </div>
      {(onCollapse || (isQuestion && actionRow)) && (
        <div className="gc-turn-side">
          {onCollapse && (
            <button type="button" className="gc-turn-collapse" aria-expanded onClick={onCollapse} aria-label="Collapse question and answer">
              <ChevronDown size={16} aria-hidden="true" />
            </button>
          )}
          {isQuestion && actionRow}
        </div>
      )}
    </div>
  )
}

export function TurnAction({ label, icon, onClick, tone }: {
  label: string
  icon: ReactNode
  onClick: () => void
  /** "failed" keeps the action in sight and red. */
  tone?: "danger" | "failed"
}) {
  return (
    <button
      type="button"
      className="gc-turn-action"
      data-tone={tone}
      aria-label={label}
      onClick={(event) => {
        event.stopPropagation()
        onClick()
      }}
    >
      {icon}
    </button>
  )
}

export function CopyAction({ text, label }: { text: string; label: string }) {
  const { outcome, run } = useActionFeedback()
  const CopyIcon = COPY_ICONS[outcome]
  const hasFailed = outcome === "failed"
  return (
    <>
      <TurnAction label={label} onClick={() => run(() => copyText(text))} tone={hasFailed ? "failed" : undefined} icon={<CopyIcon size={14} aria-hidden="true" />} />
      {hasFailed && <CopyFailedAlert />}
    </>
  )
}

export function ForkAction({ label, onFork }: { label: string; onFork: () => void }) {
  return <TurnAction label={label} onClick={onFork} icon={<GitFork size={14} aria-hidden="true" />} />
}
