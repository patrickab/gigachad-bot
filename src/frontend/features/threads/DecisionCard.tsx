// A decision a session's agent left to the user: its question, what to know, the options to pick from and the folded recommendation.
// Its text looks like an answer of the chat (`gc-markdown`).
"use client"

import type { KeyboardEvent, ReactNode } from "react"
import { X } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_ICON_CLASS } from "@/components/ui/Library"
import type { SessionDecision } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { optionCode } from "./decisionAnswers"

interface DecisionCardProps {
  decision: SessionDecision
  isPicked: (optionIndex: number) => boolean
  onPick: (optionIndex: number) => void
  /** Closes it without an answer. */
  onReject: () => void
  error: string | null
  /** The factory record the decision belongs to. */
  link?: ReactNode
  /** Options tall enough for a finger. */
  touch?: boolean
}

export function DecisionCard({ decision, isPicked, onPick, onReject, error, link, touch = false }: DecisionCardProps) {
  const { code, question, background, options, recommendation } = decision
  return (
    <article aria-label={`${code} ${question}`} className="pt-5 first:pt-0">
      <div className="flex items-start gap-2">
        <h3 className="gc-markdown min-w-0 flex-1 text-pretty font-semibold"><span className="mr-2 font-normal">{code}</span>{question}</h3>
        <IconButton icon={X} label={`Reject ${code}`} className={cn(LIBRARY_ICON_CLASS, "-mr-1 -mt-0.5 shrink-0", touch && "size-11")} onClick={onReject} />
      </div>
      {link}
      <div className="mt-1"><LaTeXMarkdown content={background} /></div>
      {options.length > 0 && (
        <ul className="-mx-2 mt-1.5">
          {options.map((option, index) => (
            <li key={option}>
              <Option isPicked={isPicked(index)} onPick={() => onPick(index)} touch={touch}>
                <span className="shrink-0">{optionCode(index)}</span>{option}
              </Option>
            </li>
          ))}
        </ul>
      )}
      {recommendation && <Disclosure summary="Recommendation" className="mt-1" contentClassName="pb-1"><LaTeXMarkdown content={recommendation} /></Disclosure>}
      <ErrorText>{error}</ErrorText>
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
      className={cn("gc-markdown flex w-full cursor-pointer gap-2 rounded-md px-2 py-1 transition-colors hover:bg-hover", touch && "min-h-11 items-center", isPicked && "bg-hover font-medium")}>
      {children}
    </div>
  )
}
