// The menu above a composer's draft and its keyboard state: suggestions while typing (`useCompletions`) or a choice
// the draft filters (`useDraftPicker`). Both take keys from `ComposerEditor`'s `onKeyDown`, before the editor's own bindings.
import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react"
import type { ComposerEditorHandle } from "@/components/ui/ComposerEditor"
import type { LucideIcon } from "lucide-react"
import { cn } from "@/lib/utils"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useLatestRequest } from "@/hooks/useLatestRequest"
import { useResetOnChange } from "@/hooks/useResetOnChange"

/** One row of the menu above the composer. */
export interface MenuItem {
  label: string
  detail?: string
  icon?: LucideIcon
  /** Monospace label, for paths. */
  mono?: boolean
}

/** One suggestion for the draft. Applying it replaces `text.slice(from, to)` with `insert`, caret at `from + caretOffset`. */
export interface ComposerCompletion extends MenuItem {
  from: number
  to: number
  insert: string
  caretOffset: number
}

/** Suggestions for `text` with the caret at `caret`, empty for none. */
export type CompleteDraft = (text: string, caret: number) => Promise<ComposerCompletion[]>

const REQUEST_DELAY_MS = 80
const NO_ANSWER: { items: ComposerCompletion[]; note?: string } = { items: [] }

/**
 * Suggestion state for a composer's draft editor.
 *
 * - `request` after every edit, debounced, only the latest answer shows
 * - `handleKey` drives the open menu (arrows, Enter/Tab apply) and reports whether it took the key; Escape closes it through an escape layer
 * - Applying edits the draft like typing, so the owner's `onChange` asks again: a directory keeps the menu open for its contents
 * - A new `complete` or `noteFor` (its source loaded more) answers the open query again; without a `complete` no menu shows
 * - `noteFor` gives a line shown under the suggestions for a draft, also when there are none
 */
export function useCompletions(complete: CompleteDraft | undefined, editorRef: RefObject<ComposerEditorHandle | null>, noteFor?: (text: string) => string | undefined) {
  const [answered, setAnswered] = useState<{ items: ComposerCompletion[]; note?: string }>(NO_ANSWER)
  const { items, note } = complete ? answered : NO_ANSWER
  const [activeIndex, setActiveIndex] = useState(0)
  const { run: runCompletion, cancel: dropCompletion } = useLatestRequest()
  const timerRef = useRef<number | undefined>(undefined)
  /** Draft of the latest request, null once closed. */
  const openQueryRef = useRef<{ text: string; caret: number } | null>(null)

  useEffect(() => () => window.clearTimeout(timerRef.current), [])

  const close = useCallback(() => {
    dropCompletion()
    openQueryRef.current = null
    window.clearTimeout(timerRef.current)
    setAnswered(NO_ANSWER)
  }, [dropCompletion])

  const request = useCallback((text: string, caret: number) => {
    if (!complete) return
    openQueryRef.current = { text, caret }
    // An answer still on its way is dropped from now on, not only once the next request goes out
    dropCompletion()
    window.clearTimeout(timerRef.current)
    timerRef.current = window.setTimeout(() => {
      void runCompletion(complete(text, caret), (next) => {
        setAnswered({ items: next, note: noteFor?.(text) })
        setActiveIndex(0)
      }, () => {})
    }, REQUEST_DELAY_MS)
  }, [complete, noteFor, dropCompletion, runCompletion])

  useEffect(() => {
    const query = openQueryRef.current
    if (query) request(query.text, query.caret)
  }, [request])

  const apply = useCallback((item: ComposerCompletion) => {
    close()
    editorRef.current?.replace(item.from, item.to, item.insert, item.from + item.caretOffset)
    editorRef.current?.focus()
  }, [close, editorRef])

  const handleKey = useCallback((event: KeyboardEvent): boolean => {
    if (items.length === 0 || event.isComposing) return false
    const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0
    if (step !== 0) setActiveIndex((index) => (index + step + items.length) % items.length)
    else if ((event.key === "Enter" && !event.shiftKey) || event.key === "Tab") apply(items[activeIndex])
    else return false
    event.preventDefault()
    return true
  }, [items, activeIndex, apply])

  useEscapeLayer(close, items.length > 0 || note !== undefined)

  return { items, note, activeIndex, setActiveIndex, request, close, apply, handleKey }
}

/** A row of a `DraftPicker`, `key` identifies the pick. */
export interface PickerItem extends MenuItem {
  key: string
}

/**
 * A choice the draft filters, shown in the menu instead of suggestions, e.g. a Pi extension's `select`.
 *
 * Attributes
 * ----------
 * label : string
 *     Accessible name of the menu.
 * items : (query: string) => PickerItem[]
 *     Rows matching the draft, best first.
 */
export interface DraftPicker {
  label: string
  items: (query: string) => PickerItem[]
  onPick: (key: string) => void
  onCancel: () => void
}

/**
 * Keyboard state of a `DraftPicker` over the draft `text`: arrows move, Enter picks, Escape cancels, `onSettled` follows either.
 *
 * - Takes every Enter while open, so the draft (the picker's query) is never sent
 * - Focuses the draft when the picker opens: the send that triggered it may have disabled, and so blurred, the editor
 */
export function useDraftPicker(picker: DraftPicker | undefined, text: string, focusDraft: () => void, onSettled: () => void) {
  const items = useMemo(() => picker?.items(text) ?? [], [picker, text])
  const [activeIndex, setActiveIndex] = useState(0)
  useResetOnChange(text, () => setActiveIndex(0))
  useResetOnChange(picker, () => setActiveIndex(0))

  const open = picker !== undefined
  useEffect(() => { if (open) focusDraft() }, [open, focusDraft])

  const pick = (key: string) => {
    picker?.onPick(key)
    onSettled()
  }
  useEscapeLayer(() => {
    picker?.onCancel()
    onSettled()
  }, open)

  const handleKey = (event: KeyboardEvent): boolean => {
    if (!picker || event.isComposing) return false
    const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0
    if (step !== 0) {
      if (items.length > 0) setActiveIndex((index) => (index + step + items.length) % items.length)
    } else if (event.key === "Enter" && !event.shiftKey) {
      const item = items[activeIndex]
      if (item) pick(item.key)
    } else return false
    event.preventDefault()
    return true
  }

  return { items, activeIndex, setActiveIndex, pick, handleKey }
}

/** List above the composer, keyboard state from `useCompletions` or `useDraftPicker`. `emptyText` or `note` keep it open without rows. */
export function CompletionMenu<Item extends MenuItem>({ items, activeIndex, onHover, onApply, label = "Suggestions", emptyText, note }: {
  items: Item[]
  activeIndex: number
  onHover: (index: number) => void
  onApply: (item: Item) => void
  label?: string
  emptyText?: string
  /** A status line under the rows, visible however far they scroll. */
  note?: string
}) {
  const listRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    listRef.current?.querySelector(`[data-index="${activeIndex}"]`)?.scrollIntoView?.({ block: "nearest" })
  }, [activeIndex, items])

  if (items.length === 0 && emptyText === undefined && note === undefined) return null
  return (
    <div className="absolute inset-x-0 bottom-full mb-2 flex max-h-72 flex-col rounded-xl border border-divider bg-surface p-1.5 shadow-[var(--shadow-xl)]">
      <div ref={listRef} role="listbox" aria-label={label} className="min-h-0 overflow-y-auto">
        {items.length === 0 && <div className="px-3 py-1.5 text-xs text-ink-subtle">{emptyText}</div>}
        {items.map((item, index) => (
          <button key={`${index}:${item.label}`} type="button" role="option" data-index={index}
            aria-selected={index === activeIndex}
            // Keep focus in the draft, its blur closes the menu
            onMouseDown={(event) => event.preventDefault()}
            onMouseEnter={() => onHover(index)}
            onClick={() => onApply(item)}
            className={cn(
              "flex w-full items-center gap-2 rounded-md px-3 py-1.5 text-left text-xs text-ink transition-colors",
              index === activeIndex && "bg-surface-elevated",
            )}
          >
            {item.icon && <item.icon className="h-3.5 w-3.5 shrink-0 text-ink-muted" />}
            <span className={cn("max-w-[60%] shrink-0 truncate", item.mono && "font-mono")}>{item.label}</span>
            {item.detail && <span className="min-w-0 flex-1 truncate text-ink-subtle">{item.detail}</span>}
          </button>
        ))}
      </div>
      {note && <div role="status" className="px-3 py-1.5 text-xs text-ink-subtle">{note}</div>}
    </div>
  )
}
