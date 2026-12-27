// Editing of a markdown document block by block: the block's source in place, a pencil in the gutter on hover.
// - A sibling of the rendered blocks with its own state: hovering re-renders nothing of the markdown
// - Blocks are matched to the source by order (sourceBlocks.ts); where that is not certain, nothing is offered
// - The source may change under an open block: saving replaces only whole blocks that still have the text last written
// - Editing: a click on the text or the gutter's pencil opens it in the composers' markdown field (markdownDraft.ts), so formulas stay drawn except the one the cursor is in
//   - A click below the last block opens it, one anywhere in a blank text starts it
//   - Blur and Ctrl/Cmd+Enter save and close. Escape discards, but with `savesWhileTyping` it keeps what is written
//   - With `savesWhileTyping` the text is also written while it is typed, for a host whose file others follow
// - The host keeps the rendered text still while a block is open: a half-typed code fence would swallow what follows it
"use client"

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef, useState, type RefObject } from "react"
import { Pencil } from "lucide-react"
import { EditorState, Prec } from "@codemirror/state"
import { EditorView, keymap } from "@codemirror/view"
import { itemEnd } from "@gigachad/chat-ui"
import { sourceBlocks, blocksShownBy, withBlock, type SourceBlock } from "@/components/content/markdown/sourceBlocks"
import { mathRanges } from "@/components/ui/composerEditor/liveMath"
import { MARKDOWN_DRAFT } from "@/components/ui/composerEditor/markdownDraft"
import { continueListOrBreakLine } from "@/components/ui/composerEditor/markdownEditing"

/** Where a click has its own meaning, so it does not open the block. */
const OWN_CLICK_SELECTOR = "a, button, input, textarea, summary, img, .gc-markdown-table-frame, .gc-diagram, .gc-markdown-block-editor"
const FORMULA_SELECTOR = ".katex"
/** Typed text reaches the source at most this often. */
const TYPING_SAVE_MS = 250

/** Where the block was clicked: the point, and the index of the list item and the formula there, -1 for none. */
interface ClickedAt { x: number; y: number; item: number; formula: number; formulaCount: number }
interface OpenBlock { element: HTMLElement; text: string; from: number; clicked: ClickedAt | null }
interface HoveredBlock { element: HTMLElement; top: number }
/** What the source holds of the open block: `text` at `from` of `source`, `opened` before any edit. */
interface WrittenBlock { source: string; from: number; text: string; opened: string }

const blockElements = (root: HTMLElement) => [...(root.querySelector(":scope > div")?.children ?? [])] as HTMLElement[]

function blockAt(root: HTMLElement, target: EventTarget | null, source: string) {
  const elements = blockElements(root)
  const index = target instanceof Node ? elements.findIndex((element) => element.contains(target)) : -1
  const block = index < 0 ? undefined : blocksShownBy(elements, source)?.[index]
  return block && { element: elements[index], from: block.from, text: source.slice(block.from, block.to) }
}

const topIn = (root: HTMLElement, element: HTMLElement) => element.getBoundingClientRect().top - root.getBoundingClientRect().top

function clickedAt(element: HTMLElement, { target, clientX, clientY }: MouseEvent): ClickedAt {
  const indexOf = (selector: string, all: Element[]) => target instanceof Element ? all.indexOf(target.closest(selector) as Element) : -1
  const formulas = [...(element.matches(FORMULA_SELECTOR) ? [element] : []), ...element.querySelectorAll(FORMULA_SELECTOR)]
  return { x: clientX, y: clientY, item: indexOf("li", [...element.querySelectorAll("li")]), formula: indexOf(FORMULA_SELECTOR, formulas), formulaCount: formulas.length }
}

/** The offset the caret starts at: in the clicked formula, else at the clicked place, which in a list stays in the clicked item. */
function caretAt(view: EditorView, clicked: ClickedAt | null): number {
  const text = view.state.doc.toString()
  if (!clicked) return text.length
  const formulas = mathRanges(view.state)
  const formula = formulas.length === clicked.formulaCount ? formulas[clicked.formula] : undefined
  if (formula) return formula.to - (formula.isDisplay ? 2 : 1)
  const place = view.posAtCoords(clicked, false)
  if (clicked.item < 0) return place
  const end = itemEnd(text, clicked.item)
  return Math.min(end, Math.max(place, view.state.doc.lineAt(end).from))
}

/** Where `source` holds exactly `text` as whole blocks, the place nearest to `from`; undefined when nowhere. */
function placeOf(source: string, text: string, from: number): number | undefined {
  const blocks = sourceBlocks(source)
  const cutsBlock = (offset: number) => blocks.some((block) => block.from < offset && offset < block.to)
  const places: number[] = []
  if (text !== "" && blocks.length > 0) {
    for (let at = source.indexOf(text); at >= 0; at = source.indexOf(text, at + 1)) {
      if (!cutsBlock(at) && !cutsBlock(at + text.length)) places.push(at)
    }
  }
  return places.sort((first, second) => Math.abs(first - from) - Math.abs(second - from))[0]
}

/** The part of `source` the open block stands for: known while all before or all after it is unchanged, else found by its text; by the text before every edit when the last one was refused. */
function writtenIn(source: string, { source: last, from, text, opened }: WrittenBlock): SourceBlock | undefined {
  const partAt = (at: number, length: number) => ({ from: at, to: at + length, type: "" })
  const end = from + text.length
  // A line's rest that changed belongs to the block
  const isSameBefore = source.startsWith(last.slice(0, end)) && /^(\n|$)/.test(source.slice(end))
  if (isSameBefore) return partAt(from, text.length)
  const moved = source.length - (last.length - from)
  const isSameAfter = moved >= 0 && source.endsWith(last.slice(from)) && /(^|\n)$/.test(source.slice(0, moved))
  if (isSameAfter) return partAt(moved, text.length)
  for (const known of [text, opened]) {
    const at = placeOf(source, known, from)
    if (at !== undefined) return partAt(at, known.length)
  }
  return undefined
}

/** Hides `element` below its editor and gives it the editor's height, null shows it again. */
function reserve(element: HTMLElement, height: number | null) {
  element.style.visibility = height === null ? "" : "hidden"
  element.style.minHeight = height === null ? "" : `${height}px`
}

export function BlockLayer({ root, readSource, writeSource, savesWhileTyping = false, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  readSource: () => string
  writeSource: (next: string) => void
  savesWhileTyping?: boolean
  onEditingChange?: (cancel: (() => void) | null) => void
}) {
  const [hovered, setHovered] = useState<HoveredBlock | null>(null)
  const [draft, setDraft] = useState<OpenBlock | null>(null)
  const written = useRef<WrittenBlock | null>(null)

  /** Opens the block at `target`, false where none is certain. */
  const open = useCallback((host: HTMLElement, target: EventTarget | null, click: MouseEvent | null) => {
    const source = readSource()
    const container = host.querySelector<HTMLElement>(":scope > div")
    const block = source.trim() === "" ? container && { element: container, from: 0, text: source } : blockAt(host, target, source)
    if (!block) return
    written.current = { source, from: block.from, text: block.text, opened: block.text }
    setHovered(null)
    setDraft({ ...block, clicked: click && clickedAt(block.element, click) })
  }, [readSource])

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
      const last = blockElements(host).at(-1)
      const isBelow = target === host && last !== undefined && event.clientY > last.getBoundingClientRect().bottom
      if (isBelow) open(host, last, null)
      else open(host, target, event)
    }
    host.addEventListener("pointerover", hover)
    host.addEventListener("pointerleave", leave)
    host.addEventListener("click", click)
    return () => {
      host.removeEventListener("pointerover", hover)
      host.removeEventListener("pointerleave", leave)
      host.removeEventListener("click", click)
    }
  }, [root, readSource, open])

  /** Writes the open block's `text`, false when the source no longer holds the block. An emptied block goes only with `isDone`: its place is needed while it is open. */
  const write = (text: string, isDone: boolean): boolean => {
    const last = written.current
    if (!last || text === last.text) return true
    const isEmptied = text.trim() === ""
    if (isEmptied && !isDone) return true
    const source = readSource()
    const block = writtenIn(source, last)
    if (!block) return false
    const next = withBlock(source, block, text)
    written.current = { ...last, source: next, from: block.from, text }
    writeSource(next)
    return true
  }
  const close = useCallback(() => setDraft(null), [])
  /** What Escape does with the open block, also when the host takes the key. */
  const escape = useRef<() => void>(close)
  const takeEscape = useCallback((run: () => void) => { escape.current = run }, [])

  const isEditing = draft !== null
  // Before the paint: the rendered text follows the source again in the same frame the editor goes
  useLayoutEffect(() => {
    if (!isEditing) return
    onEditingChange?.(() => escape.current())
    return () => onEditingChange?.(null)
  }, [isEditing, onEditingChange])

  if (draft) return <BlockEditor key={draft.from} root={root} draft={draft} savesWhileTyping={savesWhileTyping} write={write} onEscapeChange={takeEscape} onClose={close} />
  if (!hovered) return null
  return (
    <div className="gc-markdown-gutter" style={{ top: hovered.top }}>
      <button type="button" aria-label="Edit block" onClick={() => { if (root.current) open(root.current, hovered.element, null) }}><Pencil size={13} aria-hidden="true" /></button>
    </div>
  )
}

const blockTheme = EditorView.theme({
  "&": { color: "inherit", backgroundColor: "transparent" },
  "&.cm-focused": { outline: "none" },
  ".cm-scroller": { fontFamily: "inherit", lineHeight: "inherit", overflow: "visible" },
  ".cm-content": { padding: "0", caretColor: "currentColor" },
  ".cm-line": { padding: "0" },
})

/** The block's source over the hidden block, which grows with it so the text below moves along. A block whose source is gone stays open, so no typed text is lost. */
function BlockEditor({ root, draft, savesWhileTyping, write, onEscapeChange, onClose }: {
  root: RefObject<HTMLDivElement | null>
  draft: OpenBlock
  savesWhileTyping: boolean
  write: (text: string, isDone: boolean) => boolean
  /** Gets what Escape does with the block as typed so far. */
  onEscapeChange: (run: () => void) => void
  onClose: () => void
}) {
  const hostRef = useRef<HTMLDivElement>(null)
  const viewRef = useRef<EditorView | null>(null)
  const typingSave = useRef<number | null>(null)
  const { element } = draft

  const writeText = (isDone: boolean) => {
    if (typingSave.current !== null) window.clearTimeout(typingSave.current)
    typingSave.current = null
    return viewRef.current === null || write(viewRef.current.state.doc.toString(), isDone)
  }
  const save = () => { if (writeText(true)) onClose() }
  const onSaveKey = useEffectEvent(save)
  const escape = () => {
    if (savesWhileTyping) writeText(true)
    onClose()
  }
  const onEscape = useEffectEvent(escape)
  useLayoutEffect(() => onEscapeChange(escape))
  const onTypingPause = useEffectEvent(() => { writeText(false) })
  const onTyped = useEffectEvent(() => {
    if (savesWhileTyping) typingSave.current ??= window.setTimeout(() => onTypingPause(), TYPING_SAVE_MS)
  })
  const onRemoved = useEffectEvent(() => { if (typingSave.current !== null) writeText(true) })

  useLayoutEffect(() => {
    const host = hostRef.current
    if (!host || !root.current) return
    const { fontSize, fontFamily, lineHeight, color } = getComputedStyle(element)
    Object.assign(host.style, { top: `${topIn(root.current, element)}px`, fontSize, fontFamily, lineHeight, color })
    const view = new EditorView({
      parent: host,
      state: EditorState.create({
        doc: draft.text,
        extensions: [
          Prec.highest(keymap.of([
            { key: "Enter", run: continueListOrBreakLine },
            { key: "Mod-Enter", run: () => { onSaveKey(); return true } },
            { key: "Escape", run: () => { onEscape(); return true } },
          ])),
          MARKDOWN_DRAFT,
          blockTheme,
          EditorView.contentAttributes.of({ "aria-label": "Block" }),
          EditorView.updateListener.of((update) => { if (update.docChanged) onTyped() }),
        ],
      }),
    })
    viewRef.current = view
    const fit = () => reserve(element, host.offsetHeight)
    fit()
    view.dispatch({ selection: { anchor: caretAt(view, draft.clicked) } })
    view.contentDOM.focus({ preventScroll: true })
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(fit)
    observer?.observe(host)
    return () => {
      // The tab or the whole text goes away in the middle of typing
      onRemoved()
      observer?.disconnect()
      viewRef.current = null
      view.destroy()
      reserve(element, null)
    }
  }, [root, draft, element])

  return (
    <div
      ref={hostRef}
      className="gc-markdown-block-editor"
      // Removing the focused editor blurs it too, that is no leaving
      onBlur={() => { if (viewRef.current) save() }}
      onKeyDown={(event) => {
        // A host shortcut such as Ctrl+S acts on the document with this block saved
        if ((event.ctrlKey || event.metaKey) && event.key !== "Enter") {
          if (event.key === "s") save()
          return
        }
        event.stopPropagation()
      }}
    />
  )
}
