// A decision a session's agent left to the user: its question, what to know, the options to pick from and the folded recommendation.
"use client"

import type { KeyboardEvent, ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure } from "@/components/ui/Disclosure"
import type { SessionDecision } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { optionCode } from "./decisionAnswers"

interface DecisionCardProps {
  decision: SessionDecision
  isPicked: (optionIndex: number) => boolean
  onPick: (optionIndex: number) => void
  /** The factory record the decision belongs to. */
  link?: ReactNode
  /** Options tall enough for a finger. */
  touch?: boolean
}

export function DecisionCard({ decision, isPicked, onPick, link, touch = false }: DecisionCardProps) {
  const { code, question, background, options, recommendation } = decision
  return (
    <article aria-label={`${code} ${question}`} className="pt-5">
      <h3 className="text-pretty text-sm font-medium leading-snug text-ink"><span className="mr-2 text-ink-muted">{code}</span>{question}</h3>
      {link}
      <div className="mt-1 text-sm text-ink-muted"><LaTeXMarkdown content={background} compact /></div>
      {options.length > 0 && (
        <ul className="-mx-2 mt-1.5">
          {options.map((option, index) => (
            <li key={option}>
              <Option isPicked={isPicked(index)} onPick={() => onPick(index)} touch={touch}>
                <span className="shrink-0 text-ink-muted">{optionCode(index)}</span>{option}
              </Option>
            </li>
          ))}
        </ul>
      )}
      {recommendation && <Disclosure summary="Recommendation" className="mt-1" contentClassName="pb-1 text-sm text-ink-muted"><LaTeXMarkdown content={recommendation} compact /></Disclosure>}
    </article>
  )
}

/** Not a `<button>`: browsers do not let its text be selected. */
function Option({ isPicked, onPick, touch, children }: { isPicked: boolean; onPick: () => void; touch: boolean; children: ReactNode }) {
  const pickUnlessSelecting = () => {
    if (window.getSelection()?.isCollapsed !== false) onPick()
  }
  const pickByKey = (event: KeyboardEvent) => {
    if (event.repeat || (event.key !== "Enter" && event.key !== " ")) return
    event.preventDefault()
    onPick()
  }
  return (
    <div role="button" tabIndex={0} aria-pressed={isPicked} onClick={pickUnlessSelecting} onKeyDown={pickByKey}
      className={cn("flex w-full cursor-pointer gap-2 rounded-md px-2 py-1 text-sm leading-snug text-ink transition-colors hover:bg-hover", touch && "min-h-11 items-center", isPicked && "bg-hover font-medium")}>
      {children}
    </div>
  )
}
