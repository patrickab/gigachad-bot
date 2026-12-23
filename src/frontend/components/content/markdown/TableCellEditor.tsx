// Editing of the pipe tables a markdown root renders: the clicked cell's source in a textarea laid over it.
// - The rendered table stays untouched: cells are found from the DOM by position and written to the source (markdownTables.ts)
// - Enter and blur save, Escape cancels, Shift+Enter breaks the line, Tab and Shift+Tab save and move on
// - A row that changed underneath is never written: its editor stays open, so no typed text is lost
// - Backspace in an empty cell removes its row, or else its column, when that is empty
"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type MouseEvent, type RefObject } from "react"
import { cellToText, sourceTables, withCell, withColumnAdded, withoutEmptyLine, withRowAdded, type CellPosition } from "@/components/content/markdown/markdownTables"

const TABLE_SELECTOR = ".gc-markdown-table-wrap table"

interface Draft {
  position: CellPosition
  /** The row's cells as they were opened: a row inserted above moves another one to `position`. */
  row: string[]
  original: string
  text: string
}

const renderedTables = (root: HTMLElement) => [...root.querySelectorAll<HTMLTableElement>(TABLE_SELECTOR)]

function cellElement(root: HTMLElement, { table, row, column }: CellPosition): HTMLTableCellElement | undefined {
  return renderedTables(root)[table]?.rows[row]?.cells[column]
}

/** The source tables of `source`, or null when they do not match what `root` shows. */
function matchingTables(root: HTMLElement, source: string) {
  const tables = sourceTables(source)
  const rendered = renderedTables(root)
  const matches = tables.length === rendered.length && tables.every((table, index) => table.rows.length === rendered[index].rows.length)
  return matches ? tables : null
}

/** The table `draft` was opened in, or null when its row no longer stands at its position. */
function tableOf(draft: Draft, source: string) {
  const table = sourceTables(source)[draft.position.table]
  const cells = table?.rows[draft.position.row]?.cells
  const isSame = cells?.length === draft.row.length && cells.every((cell, index) => cell === draft.row[index])
  return isSame ? table : null
}

/** Table editing of one markdown root: its event handlers, and the open cell editor as `editor`. */
export function useTableEditing({ root, readSource, writeSource, onEditingChange }: {
  root: RefObject<HTMLDivElement | null>
  /** The latest source, an edit written just before included. */
  readSource: () => string
  /** Unset -> tables are read-only. */
  writeSource?: (next: string) => void
  onEditingChange?: (cancel: (() => void) | null) => void
}) {
  const [draft, setDraftState] = useState<Draft | null>(null)
  // Read by the blur that follows a cancel or a move, before React re-renders.
  const open = useRef<Draft | null>(null)
  const setDraft = useCallback((next: Draft | null) => {
    open.current = next
    setDraftState(next)
  }, [])

  const isEditing = draft !== null
  useEffect(() => {
    if (!isEditing) return
    onEditingChange?.(() => setDraft(null))
    return () => onEditingChange?.(null)
  }, [isEditing, onEditingChange, setDraft])

  const openCell = (position: CellPosition) => {
    const table = sourceTables(readSource())[position.table]
    const row = table?.rows[position.row]
    if (!row) return
    const text = cellToText(row.cells[position.column] ?? "")
    setDraft({ position, row: row.cells, original: text, text })
  }

  /** Writes and closes the open cell. False: its row changed underneath, it stays open. */
  const save = (): boolean => {
    const current = open.current
    if (!current) return true
    if (current.text !== current.original) {
      const source = readSource()
      const table = tableOf(current, source)
      if (!table) return false
      const next = withCell(source, table, current.position, current.text)
      if (next !== source) writeSource?.(next)
    }
    setDraft(null)
    return true
  }

  const move = (by: 1 | -1) => {
    const position = open.current?.position
    if (!position || !save()) return
    const table = sourceTables(readSource())[position.table]
    if (!table) return
    const width = table.rows[0].cells.length
    const index = position.row * width + position.column + by
    if (index < 0 || index >= width * table.rows.length) return
    openCell({ table: position.table, row: Math.floor(index / width), column: index % width })
  }

  const removeEmpty = (): boolean => {
    const current = open.current
    if (!current) return false
    const source = readSource()
    const table = tableOf(current, source)
    const next = table && withoutEmptyLine(source, table, current.position)
    if (!next) return false
    setDraft(null)
    writeSource?.(next)
    return true
  }

  const activate = (target: HTMLElement): boolean => {
    if (!writeSource || !root.current) return false
    const wrap = target.closest(".gc-markdown-table-frame")
    const table = wrap?.querySelector("table")
    if (!table) return false
    const tables = matchingTables(root.current, readSource())
    const index = renderedTables(root.current).indexOf(table)
    if (!tables?.[index]) return false
    const add = target.closest<HTMLElement>("[data-table-add]")?.dataset.tableAdd
    if (add) {
      const source = readSource()
      writeSource(add === "row" ? withRowAdded(source, tables[index]) : withColumnAdded(source, tables[index]))
      return true
    }
    const cell = target.closest<HTMLTableCellElement>("td, th")
    if (!cell) return false
    openCell({ table: index, row: (cell.parentElement as HTMLTableRowElement).rowIndex, column: cell.cellIndex })
    return true
  }

  const onClick = (event: MouseEvent<HTMLElement>) => {
    const target = event.target as HTMLElement
    if (target.closest("a, input, textarea") || window.getSelection()?.isCollapsed === false) return
    activate(target)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    const target = event.target as HTMLElement
    if (event.key === "Enter" && target.matches("td, th") && activate(target)) event.preventDefault()
  }

  const editor = draft && (
    <CellTextarea
      root={root}
      draft={draft}
      onChange={(text) => setDraft({ ...draft, text })}
      onBlur={save}
      onKeyDown={(event) => {
        // A host shortcut such as Ctrl+S acts on the document with this cell saved.
        if (event.ctrlKey || event.metaKey) {
          if (event.key === "s") save()
          return
        }
        event.stopPropagation()
        if (event.nativeEvent.isComposing) return
        if (event.key === "Enter" && !event.shiftKey) save()
        else if (event.key === "Escape") setDraft(null)
        else if (event.key === "Tab") move(event.shiftKey ? -1 : 1)
        else if (event.key !== "Backspace" || draft.text !== "" || !removeEmpty()) return
        event.preventDefault()
      }}
    />
  )
  return { onClick, onKeyDown, editor }
}

function CellTextarea({ root, draft, onChange, onBlur, onKeyDown }: {
  root: RefObject<HTMLDivElement | null>
  draft: Draft
  onChange: (text: string) => void
  onBlur: () => void
  onKeyDown: (event: KeyboardEvent<HTMLTextAreaElement>) => void
}) {
  const field = useRef<HTMLTextAreaElement>(null)
  const { table, row, column } = draft.position

  // Laid over the cell, as tall as its text needs.
  useLayoutEffect(() => {
    const textarea = field.current
    const cell = root.current && cellElement(root.current, draft.position)
    if (!textarea || !root.current || !cell) return
    const outer = root.current.getBoundingClientRect()
    const box = cell.getBoundingClientRect()
    textarea.style.left = `${box.left - outer.left}px`
    textarea.style.top = `${box.top - outer.top}px`
    textarea.style.width = `${box.width}px`
    textarea.style.height = "0"
    textarea.style.height = `${Math.max(box.height, textarea.scrollHeight + 2)}px`
  })

  useLayoutEffect(() => {
    if (root.current) cellElement(root.current, { table, row, column })?.scrollIntoView?.({ block: "nearest", inline: "nearest" })
    field.current?.focus({ preventScroll: true })
    field.current?.select()
  }, [root, table, row, column])

  return (
    <textarea
      ref={field}
      aria-label="Table cell"
      className="gc-markdown-cell-editor"
      value={draft.text}
      onChange={(event) => onChange(event.target.value)}
      onBlur={onBlur}
      onKeyDown={onKeyDown}
    />
  )
}
