// The text editor inside an architecture card: drafts, caret moves between title and bullets, and the text to commit on leaving.
// Only `editTitle` and `editBullets` count as the user's edits, which is what lets useCardFit resize the card.
import { useEffectEvent, useLayoutEffect, useRef, useState, type KeyboardEvent, type RefObject } from "react"
import { flushSync } from "react-dom"
import { isModKey } from "@/lib/utils"
import type { ArchitectureNodeData } from "./architectureFlow"

interface PendingFocus {
  index: number
  cursor: number
}

/**
 * A card's text editor: the title and bullet drafts, moving the caret between
 * them, and `finishText`, which the card calls once when the focus leaves it. Typing
 * only touches the drafts, so moving from the heading into the bullets never turns a new
 * node into an element mid-edit (that swaps its id and would drop the caret).
 */
export function useCardText(data: ArchitectureNodeData, cardRef: RefObject<HTMLDivElement | null>) {
  const titleRef = useRef<HTMLTextAreaElement>(null)
  const bulletRefs = useRef<Array<HTMLTextAreaElement | null>>([])
  const [editingTitle, setEditingTitle] = useState(false)

  // Model updates refresh the drafts only while nobody is typing in this card.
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
  // The title is one line of the model, wrapped only on screen: a pasted line break becomes a space.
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
    // Strip a bullet glyph or dash the user typed or pasted at the line start.
    const bullets = bulletDrafts.map((line) => line.replace(/^\s*[•-]\s?/, "").trim()).filter(Boolean)
    // Leaving drops empty lines locally too, even when nothing reaches the model. At once, as the card
    // is measured right after this for the size to save.
    if (bullets.length !== bulletDrafts.length) flushSync(() => setBulletDrafts(bullets))
    if (title === data.title && bullets.join("\n") === data.bullets.join("\n")) return null
    return { title, bullets }
  }

  // ArrowDown moves into the bullets; Enter does too, starting the first one if there is none.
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
      // Enter on an empty bullet finishes the card: focus leaves, `finishText` drops the line, the card commits.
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
      // Inside a wrapped bullet the arrow moves the caret between visual lines;
      // only when the browser leaves the caret where it was (first/last line) do we hop rows.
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
  // Starts a new bullet below the others, or reuses a trailing empty one.
  const startBullet = () => {
    const last = bulletDrafts.length - 1
    if (last >= 0 && !bulletDrafts[last].trim()) { focusBullet(last, 0); return }
    setBulletDrafts([...bulletDrafts, ""])
    focusBullet(bulletDrafts.length, 0)
  }

  const claimTitleEdit = useEffectEvent(() => {
    if (data.claimAutoEdit?.(data.id)) setEditingTitle(true)
  })
  // Mount only: a freshly created node claims its one-time edit, nothing else does.
  // eslint-disable-next-line react-hooks/set-state-in-effect -- claiming consumes the surface's one-shot token, which must follow the commit rather than a render that may be discarded
  useLayoutEffect(() => claimTitleEdit(), [])
  useLayoutEffect(() => {
    if (!editingTitle) return
    // A textarea starts with its caret before the text, editing starts behind it.
    const end = titleRef.current?.value.length ?? 0
    titleRef.current?.setSelectionRange(end, end)
    // React Flow keeps a new node visibility:hidden until it has measured it,
    // and a hidden input silently refuses focus, so retry for a few frames.
    let frame = 0
    let attempts = 0
    const focusTitle = () => {
      const input = titleRef.current
      if (!input || document.activeElement === input) return
      input.focus()
      if (document.activeElement !== input && attempts++ < 10) frame = requestAnimationFrame(focusTitle)
    }
    focusTitle()
    return () => cancelAnimationFrame(frame)
  }, [editingTitle])

  return { titleRef, bulletRefs, editingTitle, setEditingTitle, titleDraft, editTitle, bulletDrafts, editBullet, startBullet, textEditCount, finishText, handleTitleKeyDown, handleBulletKeyDown }
}
