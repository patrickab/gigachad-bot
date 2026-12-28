// The text editor inside an architecture card: drafts, caret moves between title and bullets, and the text to save on leaving.
import { useEffectEvent, useLayoutEffect, useRef, useState, type KeyboardEvent, type RefObject } from "react"
import { flushSync } from "react-dom"
import { isModKey } from "@/lib/utils"
import type { ArchitectureNodeData } from "./architectureFlow"

/** A bullet or dash typed or pasted at the start of a line. */
const BULLET_GLYPH = /^\s*[•-]\s?/

interface PendingFocus {
  index: number
  cursor: number
}

/**
 * A card's title and bullet drafts. Typing changes only the drafts: call `finishText` when the focus leaves the card for the text
 * to save. Saving earlier would give a new node its element id mid-edit and drop the caret.
 */
export function useCardText(data: ArchitectureNodeData, { cardRef, isMeasured }: {
  cardRef: RefObject<HTMLDivElement | null>
  /** Whether React Flow has measured the card, which it keeps hidden and thus unfocusable until then. */
  isMeasured: boolean
}) {
  const titleRef = useRef<HTMLTextAreaElement>(null)
  const bulletRefs = useRef<Array<HTMLTextAreaElement | null>>([])
  const [editingTitle, setEditingTitle] = useState(false)

  // A change of the model must not replace what is being typed
  const [titleDraft, setTitleDraft] = useState(data.title)
  const refreshTitleDraft = useEffectEvent((title: string) => {
    if (cardRef.current?.contains(document.activeElement)) return
    setTitleDraft(title)
  })
  useLayoutEffect(() => refreshTitleDraft(data.title), [data.title])
  const [bulletDrafts, setBulletDrafts] = useState<string[]>(() => [...data.bullets])
  const refreshBulletDrafts = useEffectEvent((bullets: readonly string[]) => {
    if (cardRef.current?.contains(document.activeElement)) return
    setBulletDrafts([...bullets])
  })
  useLayoutEffect(() => refreshBulletDrafts(data.bullets), [data.bullets])
  const [pendingFocus, setPendingFocus] = useState<PendingFocus | null>(null)
  useLayoutEffect(() => {
    if (!pendingFocus) return
    const el = bulletRefs.current[pendingFocus.index]
    el?.focus()
    el?.setSelectionRange(pendingFocus.cursor, pendingFocus.cursor)
  }, [pendingFocus])
  const focusBullet = (index: number, cursor: number) => setPendingFocus({ index, cursor })

  const [textEditCount, setTextEditCount] = useState(0)
  const countTextEdit = () => setTextEditCount((count) => count + 1)
  // A title is one line of the model: a pasted line break becomes a space
  const editTitle = (text: string) => {
    setTitleDraft(text.replace(/\s*\n\s*/g, " "))
    countTextEdit()
  }
  const editBullets = (next: string[]) => {
    setBulletDrafts(next)
    countTextEdit()
  }
  /** Ends the edit; answers the text to save, null when it is the saved one. */
  const finishText = (): Pick<ArchitectureNodeData, "title" | "bullets"> | null => {
    setTextEditCount(0)
    const title = titleDraft
    const bullets = bulletDrafts.map((line) => line.replace(BULLET_GLYPH, "").trim()).filter(Boolean)
    // At once, as the card is measured right after this for the size to save
    if (bullets.length !== bulletDrafts.length) flushSync(() => setBulletDrafts(bullets))
    if (title === data.title && bullets.join("\n") === data.bullets.join("\n")) return null
    return { title, bullets }
  }

  const handleTitleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "ArrowDown" && bulletDrafts.length > 0) {
      event.preventDefault()
      focusBullet(0, 0)
    } else if (event.key === "Enter") {
      event.preventDefault()
      if (bulletDrafts.length === 0) editBullets([""])
      focusBullet(0, 0)
    }
  }
  const handleBulletKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>, index: number) => {
    const textarea = event.currentTarget
    if (event.key === "Enter" && !event.shiftKey && !textarea.value.trim()) {
      event.preventDefault()
      textarea.blur()
    } else if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault()
      const pos = textarea.selectionStart
      const next = [...bulletDrafts]
      next.splice(index, 1, textarea.value.slice(0, pos), textarea.value.slice(pos))
      editBullets(next)
      focusBullet(index + 1, 0)
    } else if (event.key === "Backspace" && index > 0 && textarea.selectionStart === 0 && textarea.selectionEnd === 0) {
      event.preventDefault()
      const mergeAt = bulletDrafts[index - 1].length
      const next = [...bulletDrafts]
      next.splice(index - 1, 2, next[index - 1] + next[index])
      editBullets(next)
      focusBullet(index - 1, mergeAt)
    } else if ((event.key === "ArrowUp" || event.key === "ArrowDown") && !event.shiftKey && !event.altKey && !isModKey(event)) {
      // In a wrapped bullet the browser moves the caret between its lines. Only when it leaves the caret where it was, on the
      // first or last line, the arrow leads to the next field.
      const before = textarea.selectionStart
      const target = index + (event.key === "ArrowUp" ? -1 : 1)
      requestAnimationFrame(() => {
        if (!textarea.isConnected || textarea.selectionStart !== before || textarea.selectionEnd !== before) return
        if (target < 0) { setEditingTitle(true); return }
        if (target >= bulletDrafts.length) return
        focusBullet(target, Math.min(before, bulletDrafts[target].length))
      })
    }
  }
  const editBullet = (index: number, text: string) => editBullets(bulletDrafts.map((line, i) => i === index ? text : line))
  /** Puts the caret into a new last bullet, or into the last one when it is still empty. */
  const startBullet = () => {
    const last = bulletDrafts.length - 1
    if (last >= 0 && !bulletDrafts[last].trim()) { focusBullet(last, 0); return }
    setBulletDrafts([...bulletDrafts, ""])
    focusBullet(bulletDrafts.length, 0)
  }

  const claimTitleEdit = useEffectEvent(() => {
    if (data.claimAutoEdit?.(data.id)) setEditingTitle(true)
  })
  // eslint-disable-next-line react-hooks/set-state-in-effect -- claiming consumes the surface's one-shot token, which must follow the commit rather than a render that may be discarded
  useLayoutEffect(() => claimTitleEdit(), [])
  useLayoutEffect(() => {
    const input = titleRef.current
    if (!editingTitle || !isMeasured || !input) return
    input.setSelectionRange(input.value.length, input.value.length)
    input.focus()
  }, [editingTitle, isMeasured])

  return { titleRef, bulletRefs, editingTitle, setEditingTitle, titleDraft, editTitle, bulletDrafts, editBullet, startBullet, textEditCount, finishText, handleTitleKeyDown, handleBulletKeyDown }
}
