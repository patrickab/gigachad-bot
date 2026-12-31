// How a transcript shows factory events: as cards, or as the text the agent got. Alt+V switches the whole tab, remembered per tab;
// a card's own switch flips only that card.
"use client"

import { createContext, useContext, useState } from "react"
import { Factory, FileText, LayoutList, Reply } from "lucide-react"
import { StaticRow } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { callFactory, refreshShownFactoryReads } from "@/lib/client"
import type { FactoryWaveMessage } from "@/lib/domain/factory"
import { useReadTabActive } from "@/contexts/TabContext"
import { useEventListener } from "@/hooks/useEventListener"
import { isAltOnly, isKeyOwnedByTarget, describeError } from "@/lib/utils"
import { FactoryCard } from "./FactoryCard"
import { orchestratorQuestionWave, type FactoryCard as Card } from "./factoryCard"

/** Followed by the tab's id. */
export const FACTORY_VIEW_STORAGE_KEY = "gc.pi.factoryView"

export interface FactoryView {
  isAgentTextShown: boolean
  openFile?: (path: string, line?: number) => void
}

const FactoryViewContext = createContext<FactoryView>({ isAgentTextShown: false })

/** Keep its value stable: every factory event of the tab reads it. */
export const FactoryViewProvider = FactoryViewContext.Provider

function readAgentTextShown(tabId: string | null): boolean {
  if (tabId === null) return false
  try {
    return sessionStorage.getItem(`${FACTORY_VIEW_STORAGE_KEY}:${tabId}`) === "text"
  } catch {
    return false
  }
}

function storeAgentTextShown(tabId: string | null, isShown: boolean) {
  if (tabId === null) return
  try {
    if (isShown) sessionStorage.setItem(`${FACTORY_VIEW_STORAGE_KEY}:${tabId}`, "text")
    else sessionStorage.removeItem(`${FACTORY_VIEW_STORAGE_KEY}:${tabId}`)
  } catch {
    // Storage unavailable: the switch holds for this page only
  }
}

/** Whether the tab shows the agent's text. While `active` and the tab in front, Alt+V toggles it from anywhere but a terminal. */
export function useIsAgentTextShown(tabId: string | null, active: boolean): boolean {
  const [state, setState] = useState(() => ({ tabId, isShown: readAgentTextShown(tabId) }))
  const current = state.tabId === tabId ? state : { tabId, isShown: readAgentTextShown(tabId) }
  if (current !== state) setState(current)
  const readIsTabActive = useReadTabActive()
  useEventListener("window", "keydown", (event) => {
    if (!readIsTabActive() || !isAltOnly(event) || (event.code !== "KeyV" && event.key.toLowerCase() !== "v") || isKeyOwnedByTarget(event)) return
    event.preventDefault()
    const isShown = !current.isShown
    storeAgentTextShown(tabId, isShown)
    setState({ tabId, isShown })
  }, { active })
  return current.isShown
}

interface FactoryEventProps {
  card: Card
  /** What the agent got: the notice's content or the tool result's text. */
  text: string
}

export function FactoryEvent({ card, text }: FactoryEventProps) {
  const { isAgentTextShown: isTabAgentTextShown, openFile } = useContext(FactoryViewContext)
  const [flipped, setFlipped] = useState(false)
  const isAgentTextShown = isTabAgentTextShown !== flipped
  const questionWave = orchestratorQuestionWave(card)
  const [answering, setAnswering] = useState(false)
  const actions = (
    <>
      {questionWave !== null && <IconButton icon={Reply} label="Answer the orchestrator" onClick={() => setAnswering(true)} />}
      <IconButton icon={isAgentTextShown ? LayoutList : FileText} label={isAgentTextShown ? "Show the card" : "Show the agent's text"} onClick={() => setFlipped((value) => !value)} />
    </>
  )
  return (
    <div className="my-1">
      {isAgentTextShown ? (
        <>
          <StaticRow icon={Factory} summary={<span className="min-w-0 flex-1 truncate">{card.title}</span>} actions={actions} />
          <pre data-agent-text className="m-0 whitespace-pre-wrap break-words pl-5 font-sans text-xs text-ink-muted">{text}</pre>
        </>
      ) : (
        <FactoryCard card={card} onOpenFile={openFile} actions={actions} className="" />
      )}
      {questionWave !== null && <OrchestratorAnswer wave={questionWave} open={answering} onClose={() => setAnswering(false)} />}
    </div>
  )
}

function OrchestratorAnswer({ wave, open, onClose }: { wave: string; open: boolean; onClose: () => void }) {
  const [draft, setDraft] = useState("")
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [answered, setAnswered] = useState<string | null>(null)

  const send = async (text: string) => {
    setSending(true)
    setError(null)
    try {
      await callFactory<FactoryWaveMessage>("waves.message", { id: wave, text })
      refreshShownFactoryReads("waves.list")
      setAnswered(text)
      setDraft("")
      onClose()
    } catch (failure) {
      setError(describeError(failure))
    } finally {
      setSending(false)
    }
  }

  return (
    <>
      {open && (
        <div className="pl-5">
          <input
            aria-label="Answer"
            autoFocus
            value={draft}
            disabled={sending}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.nativeEvent.isComposing) return
              if (event.key === "Escape") {
                event.preventDefault()
                event.stopPropagation()
                onClose()
              } else if (event.key === "Enter" && !event.shiftKey && draft.trim()) {
                event.preventDefault()
                void send(draft.trim())
              }
            }}
            className="w-full rounded-md bg-transparent px-1 py-1 text-ink outline-none disabled:opacity-40"
          />
          <ErrorText>{error}</ErrorText>
        </div>
      )}
      {answered !== null && <p className="pl-5 text-xs text-ink-muted">answered: {answered}</p>}
    </>
  )
}
