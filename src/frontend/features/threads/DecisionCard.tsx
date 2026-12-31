// What a session's agent left to the user, one line each: pressing a line shows its answers, its bullet unfolds the context where it has any.
// Its text looks like an answer of the chat (`gc-markdown`).
"use client"

import { useState, type KeyboardEvent, type ReactNode } from "react"
import { Check, X } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_ICON_CLASS } from "@/components/ui/Library"
import type { SessionDecision } from "@/lib/domain/threads"
import { cn } from "@/lib/utils"
import { BulletLine } from "./BulletLine"
import { choicesOf } from "./decisionAnswers"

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
  const { code, question, background } = decision
  const [areChoicesShown, setChoicesShown] = useState(false)
  const choices = choicesOf(decision)
  const isToDo = choices.length === 1
  const line = <><strong className="font-semibold">{code}:</strong> {question}{picked && <span className="font-semibold"> → {picked}</span>}</>
  const pick = (choice: string) => {
    onPick(choice)
    setChoicesShown(false)
  }
  return (
    <article aria-label={`${code} ${question}`}>
      <BulletLine name={code} touch={touch}
        details={(background || link) && <>{link}{background && <LaTeXMarkdown content={background} />}</>}
        below={areChoicesShown && (
          <div role="group" aria-label={`Answers to ${code}`} className={cn("flex flex-wrap gap-1 pl-7", touch && "pl-12")}>
            {choices.map((choice) => <Pressable key={choice} aria-pressed={picked === choice} onPress={() => pick(choice)} touch={touch} className={cn(picked === choice && "bg-hover font-medium")}>{choice}</Pressable>)}
          </div>
        )}>
        {choices.length === 0
          ? <p className={cn("gc-markdown min-w-0 flex-1 text-pretty px-1", touch && "px-2")}>{line}</p>
          : <Pressable onPress={() => isToDo ? pick(choices[0]) : setChoicesShown(!areChoicesShown)} touch={touch} className="flex-1"
              {...(isToDo ? { "aria-pressed": picked !== null } : { "aria-expanded": areChoicesShown })}>
              <span className="min-w-0">{line}</span>
            </Pressable>}
        {isToDo && picked && <Check aria-hidden className="mt-1 h-4 w-4 shrink-0 text-ink-muted" />}
        <IconButton icon={X} label={`Reject ${code}`} className={cn(LIBRARY_ICON_CLASS, "shrink-0", touch && "size-11")} onClick={onReject} />
      </BulletLine>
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
