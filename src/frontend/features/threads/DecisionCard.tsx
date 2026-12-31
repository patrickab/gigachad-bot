// What a session's agent left to the user, one line each: pressing a line shows its answers, its bullet unfolds the context where it has any.
// Its text looks like an answer of the chat (`gc-markdown`).
"use client"

import { useId, useState, type KeyboardEvent, type ReactNode } from "react"
import { Check, ChevronRight, X } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_ICON_CLASS } from "@/components/ui/Library"
import type { SessionDecision } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { choicesOf } from "./decisionAnswers"

/** A longer recommendation, as agents wrote them before they were part of the line, is context. */
const MAX_INLINE_RECOMMENDATION_LENGTH = 100

const isInline = (recommendation: string) => recommendation.length <= MAX_INLINE_RECOMMENDATION_LENGTH && !recommendation.includes("\n")

interface DecisionCardProps {
  decision: SessionDecision
  /** The answer that waits to be sent. */
  picked: string | null
  onPick: (choice: string) => void
  /** Closes it without an answer. */
  onReject: () => void
  error: string | null
  /** The factory record the decision belongs to. */
  link?: ReactNode
  /** Rows tall enough for a finger. */
  touch?: boolean
}

export function OpenItems({ children }: { children: ReactNode }) {
  return <>
    <h3 className="gc-markdown font-semibold">Open for you</h3>
    <div className="mt-1.5 flex flex-col gap-0.5">{children}</div>
  </>
}

export function DecisionCard({ decision, picked, onPick, onReject, error, link, touch = false }: DecisionCardProps) {
  const { code, question, background, recommendation } = decision
  const [areChoicesShown, setChoicesShown] = useState(false)
  const [isContextShown, setContextShown] = useState(false)
  const contextId = useId()
  const choices = choicesOf(decision)
  const isToDo = choices.length === 1
  const context = [background, isInline(recommendation) ? "" : recommendation].filter(Boolean).join("\n\n")
  const hasContext = Boolean(context || link)
  const line = <><strong className="font-semibold">{code}:</strong> {question}{isInline(recommendation) && recommendation && ` ${recommendation}`}{picked && <span className="font-semibold"> → {picked}</span>}</>
  const pick = (choice: string) => {
    onPick(choice)
    setChoicesShown(false)
  }
  return (
    <article aria-label={`${code} ${question}`}>
      <div className={cn("flex items-start gap-1", touch && "items-center")}>
        {hasContext
          ? <button type="button" aria-label={`Details of ${code}`} aria-expanded={isContextShown} aria-controls={isContextShown ? contextId : undefined} onClick={() => setContextShown(!isContextShown)}
              className={cn("flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink", touch && "size-11")}>
              <ChevronRight aria-hidden className={cn("h-3.5 w-3.5 transition-transform", isContextShown && "rotate-90")} />
            </button>
          : <span aria-hidden className={cn("flex h-6 w-6 shrink-0 items-center justify-center", touch && "size-11")}><span className="size-1 rounded-full bg-ink-faint" /></span>}
        {choices.length === 0
          ? <p className={cn("gc-markdown min-w-0 flex-1 text-pretty px-1", touch && "px-2")}>{line}</p>
          : <Pressable onPress={() => isToDo ? pick(choices[0]) : setChoicesShown(!areChoicesShown)} touch={touch} className="flex-1"
              {...(isToDo ? { "aria-pressed": picked !== null } : { "aria-expanded": areChoicesShown })}>
              <span className="min-w-0">{line}</span>
            </Pressable>}
        {isToDo && picked && <Check aria-hidden className="mt-1 h-4 w-4 shrink-0 text-ink-muted" />}
        <IconButton icon={X} label={`Reject ${code}`} className={cn(LIBRARY_ICON_CLASS, "shrink-0", touch && "size-11")} onClick={onReject} />
      </div>
      {areChoicesShown && (
        <div role="group" aria-label={`Answers to ${code}`} className={cn("flex flex-wrap gap-1 pl-7", touch && "pl-12")}>
          {choices.map((choice) => <Pressable key={choice} aria-pressed={picked === choice} onPress={() => pick(choice)} touch={touch} className={cn(picked === choice && "bg-hover font-medium")}>{choice}</Pressable>)}
        </div>
      )}
      {isContextShown && <div id={contextId} className={cn("py-1 pl-8", touch && "pl-14")}>{link}<LaTeXMarkdown content={context} /></div>}
      <ErrorText className={touch ? "pl-14" : "pl-8"}>{error}</ErrorText>
    </article>
  )
}

interface PressableProps {
  onPress: () => void
  touch: boolean
  className?: string
  children: ReactNode
  "aria-pressed"?: boolean
  "aria-expanded"?: boolean
}

/** Not a `<button>`: browsers do not let its text be selected. */
function Pressable({ onPress, touch, className, children, ...aria }: PressableProps) {
  const pressUnlessSelecting = () => {
    if (window.getSelection()?.isCollapsed !== false) onPress()
  }
  const pressByKey = (event: KeyboardEvent) => {
    if (event.repeat || (event.key !== "Enter" && event.key !== " ")) return
    event.preventDefault()
    onPress()
  }
  return (
    <div role="button" tabIndex={0} {...aria} onClick={pressUnlessSelecting} onKeyDown={pressByKey}
      className={cn("gc-markdown min-w-0 cursor-pointer text-pretty rounded-md px-1 transition-colors hover:bg-hover", touch && "flex min-h-11 items-center px-2", className)}>
      {children}
    </div>
  )
}
