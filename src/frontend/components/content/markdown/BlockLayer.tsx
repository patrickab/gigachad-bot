// Editing of a markdown document block by block: the block's source in place, a pencil in the gutter on hover.
// - A sibling of the rendered blocks with its own state: hovering re-renders nothing of the markdown
// - Blocks are matched to the source by order (sourceBlocks.ts); where that is not certain, nothing is offered
// - The source may change under an open block: saving replaces only a whole block that still has the original text
// - Editing: a click on the text or the gutter's pencil opens it, blur and Ctrl/Cmd+Enter save, Escape cancels, lists by listEditing.ts
"use client"

import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react"
import { Pencil } from "lucide-react"
import { handleListKey, itemEnd } from "@gigachad/chat-ui"
import { blocksShownBy, sourceBlocks, withBlock, type SourceBlock } from "@/components/content/markdown/sourceBlocks"

/** Where a click has its own meaning, so it does not open the block. */
const OWN_CLICK_SELECTOR = "a, button, input, textarea, summary, img, .gc-markdown-table-frame, .gc-diagram, .gc-markmap"

interface OpenBlock { element: HTMLElement; original: string; text: string; from: number; caret: number }
interface HoveredBlock { element: HTMLElement; top: number }

const blockElements = (root: HTMLElement) => [...(root.querySelector(":scope > div")?.children ?? [])] as HTMLElement[]

function blockAt(root: HTMLElement, target: EventTarget | null, source: string) {
  const elements = blockElements(root)
  const index = target instanceof Node ? elements.findIndex((element) => element.contains(target)) : -1
  const block = index < 0 ? undefined : blocksShownBy(elements, source)?.[index]
  return block && { element: elements[index], from: block.from, text: source.slice(block.from, block.to) }
}

const topIn = (root: HTMLElement, element: HTMLElement) => element.getBoundingClientRect().top - root.getBoundingClientRect().top

function draftAt(root: HTMLElement, target: EventTarget | null, source: string): OpenBlock | null {
  const block = blockAt(root, target, source)
  if (!block) return null
  // In a list the caret goes to the clicked item, so Enter continues there
  const item = target instanceof Element ? target.closest("li") : null
  const index = item ? [...block.element.querySelectorAll("li")].indexOf(item) : -1
  return { ...block, original: block.text, caret: index < 0 ? block.text.length : itemEnd(block.text, index) }
}

/** The block of `source` with exactly the text `original` that lies nearest to `from`. */
function nearestBlock(source: string, original: string, from: number): SourceBlock | undefined {
  const unchanged = sourceBlocks(source).filter((block) => source.slice(block.from, block.to) === original)
  const distance = (block: SourceBlock) => Math.abs(block.from - from)
  return unchanged.sort((first, second) => distance(first) - distance(second))[0]
}

/** Hides `element` below its editor and gives it the editor's height, null shows it again. */
function reserve(element: HTMLElement, height: number | null) {
  element.style.visibility = height === null ? "" : "hidden"
  element.style.minHeight = height === null ? "" : `${height}px`
}

export function BlockLayer({ root, readSource, writeSource, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  readSource: () => string
  writeSource: (next: string) => void
  onEditingChange?: (cancel: (() => void) | null) => void
}) {
  const [hovered, setHovered] = useState<HoveredBlock | null>(null)
  const [draft, setDraft] = useState<OpenBlock | null>(null)

  const editHovered = () => {
    if (!root.current || !hovered) return
    setDraft(draftAt(root.current, hovered.element, readSource()))
    setHovered(null)
  }

  useEffect(() => {
    const host = root.current
    if (!host) return
    let shown: Element | null = null
    const hover = (event: PointerEvent) => {
      const target = event.target as Element
      if (target.closest(".gc-markdown-gutter")) return
      const element = blockElements(host).find((candidate) => candidate.contains(target))
      if (!element || element === shown) return
      shown = element
      const block = blockAt(host, target, readSource())
      setHovered(block ? { element: block.element, top: topIn(host, block.element) } : null)
    }
    const leave = () => { shown = null; setHovered(null) }
    const click = (event: MouseEvent) => {
      const target = event.target as Element
      if (event.defaultPrevented || target.closest(OWN_CLICK_SELECTOR) || window.getSelection()?.isCollapsed === false) return
      const block = draftAt(host, target, readSource())
      if (!block) return
      setHovered(null)
      setDraft(block)
    }
    host.addEventListener("pointerover", hover)
    host.addEventListener("pointerleave", leave)
    host.addEventListener("click", click)
    return () => {
      host.removeEventListener("pointerover", hover)
      host.removeEventListener("pointerleave", leave)
      host.removeEventListener("click", click)
    }
  }, [root, readSource])

  const isEditing = draft !== null
  useEffect(() => {
    if (!isEditing) return
    onEditingChange?.(() => setDraft(null))
    return () => onEditingChange?.(null)
  }, [isEditing, onEditingChange])

  /** Writes the open block; one that changed underneath stays open, so no typed text is lost. */
  const save = () => {
    if (!draft) return
    const source = readSource()
    const { original, text } = draft
    if (text !== original) {
      const block = nearestBlock(source, original, draft.from)
      if (!block) return
      writeSource(withBlock(source, block, text))
    }
    setDraft(null)
  }

  if (draft) return <BlockEditor root={root} draft={draft} onChange={(text) => setDraft({ ...draft, text })} onSave={save} onCancel={() => setDraft(null)} />
  if (!hovered) return null
  return (
    <div className="gc-markdown-gutter" style={{ top: hovered.top }}>
      <button type="button" aria-label="Edit block" onClick={editHovered}><Pencil size={13} aria-hidden="true" /></button>
    </div>
  )
}

/** The block's source over the hidden block, which grows with it so the text below moves along. */
function BlockEditor({ root, draft, onChange, onSave, onCancel }: {
  root: RefObject<HTMLDivElement | null>
  draft: OpenBlock
  onChange: (text: string) => void
  onSave: () => void
  onCancel: () => void
}) {
  const field = useRef<HTMLTextAreaElement>(null)
  const { element, text, caret } = draft

  useLayoutEffect(() => {
    const textarea = field.current
    if (!textarea || !root.current) return
    textarea.style.top = `${topIn(root.current, element)}px`
    textarea.style.height = "0"
    const height = textarea.scrollHeight
    textarea.style.height = `${height}px`
    reserve(element, height)
  }, [root, element, text])

  useLayoutEffect(() => {
    field.current?.focus({ preventScroll: true })
    field.current?.setSelectionRange(caret, caret)
    return () => reserve(element, null)
  }, [element, caret])

  return (
    <textarea
      ref={field}
      aria-label="Block"
      className="gc-markdown-block-editor"
      value={text}
      onChange={(event) => onChange(event.target.value)}
      onBlur={onSave}
      onKeyDown={(event) => {
        if (event.ctrlKey || event.metaKey) {
          // A host shortcut such as Ctrl+S acts on the document with this block saved
          if (event.key === "s" || event.key === "Enter") onSave()
          if (event.key === "Enter") event.stopPropagation()
          return
        }
        event.stopPropagation()
        if (event.key === "Escape") onCancel()
        else handleListKey(event)
      }}
    />
  )
}
