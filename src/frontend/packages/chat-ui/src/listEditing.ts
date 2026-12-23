// Enter and Tab in a markdown list, shared by every text input that edits markdown (textareas here, the composer's CodeMirror).
// - Enter after text opens the next item at the same level (numbers count up, a task item opens an unchecked one)
// - Enter on an empty item moves it one level out, on the outermost level it ends the list
// - Tab nests the item under the one above, Shift+Tab moves it out
import type { KeyboardEvent } from "react"

/** Replaces `from`-`to` with `insert`, the caret goes to `caret`. */
export interface TextEdit { from: number; to: number; insert: string; caret: number }

interface Item { indentation: string; marker: string; spacing: string; task: string; content: string }

const ITEM_PATTERN = /^(\s*)([-*+]|\d+[.)])( +)(\[[ xX]\] +)?(.*)$/
const FENCE_PATTERN = /^\s*(```|~~~)/

function parseItem(line: string): Item | null {
  const match = ITEM_PATTERN.exec(line)
  return match && { indentation: match[1], marker: match[2], spacing: match[3], task: match[4] ?? "", content: match[5] }
}

/** The end of the `index`-th list item's first line in `text`, or the end of `text`. */
export function itemEnd(text: string, index: number): number {
  let end = -1
  let isFenced = false
  let items = 0
  for (const line of text.split("\n")) {
    end += line.length + 1
    if (FENCE_PATTERN.test(line)) isFenced = !isFenced
    else if (!isFenced && parseItem(line) && items++ === index) return end
  }
  return text.length
}

function markerAfter(marker: string): string {
  const number = Number.parseInt(marker, 10)
  return Number.isNaN(number) ? marker : `${number + 1}${marker.slice(-1)}`
}

/** The nearest item above `lines[index]` whose indentation is shorter than `indentation`: the parent. */
function parentItem(lines: readonly string[], index: number, indentation: string): Item | null {
  for (let above = index - 1; above >= 0; above--) {
    const item = parseItem(lines[above])
    if (item && item.indentation.length < indentation.length) return item
    if (!item && lines[above].trim() !== "" && !/^\s/.test(lines[above])) return null
  }
  return null
}

function lineAt(text: string, cursor: number) {
  const from = text.lastIndexOf("\n", cursor - 1) + 1
  const end = text.indexOf("\n", cursor)
  const lines = text.slice(0, from).split("\n")
  return { from, to: end < 0 ? text.length : end, lines, index: lines.length - 1 }
}

function movedOut(text: string, cursor: number, item: Item): TextEdit | null {
  const { from, to, lines, index } = lineAt(text, cursor)
  const parent = parentItem(lines, index, item.indentation)
  if (!parent) return null
  const start = `${parent.indentation}${markerAfter(parent.marker)}${parent.spacing}${parent.task && "[ ] "}`
  return { from, to, insert: start + item.content, caret: from + start.length + item.content.length }
}

/** What Enter does with the caret at the end of a list item, null outside of one. */
export function listEnter(text: string, cursor: number): TextEdit | null {
  const { from, to } = lineAt(text, cursor)
  const item = cursor === to ? parseItem(text.slice(from, to)) : null
  if (!item) return null
  if (item.content.trim() === "") return movedOut(text, cursor, item) ?? { from, to, insert: "", caret: from }
  const insert = `\n${item.indentation}${markerAfter(item.marker)}${item.spacing}${item.task && "[ ] "}`
  return { from: cursor, to: cursor, insert, caret: cursor + insert.length }
}

/** What Tab (`outdent`: Shift+Tab) does in a list item, null outside of one. An item that can't move answers an edit without change. */
export function listTab(text: string, cursor: number, outdent: boolean): TextEdit | null {
  const { from, to, lines, index } = lineAt(text, cursor)
  const item = parseItem(text.slice(from, to))
  if (!item) return null
  const unchanged = { from: cursor, to: cursor, insert: "", caret: cursor }
  if (outdent) return movedOut(text, cursor, item) ?? unchanged
  const above = index > 0 ? parseItem(lines[index - 1]) : null
  if (!above || above.indentation.length < item.indentation.length) return unchanged
  // Nested content starts below the parent's text; a nested numbered list counts from one
  const indentation = above.indentation.length > item.indentation.length
    ? above.indentation
    : item.indentation + " ".repeat(item.marker.length + item.spacing.length)
  const marker = /^\d/.test(item.marker) ? `1${item.marker.slice(-1)}` : item.marker
  const start = `${indentation}${marker}${item.spacing}${item.task}`
  return { from, to, insert: start + item.content, caret: from + start.length + item.content.length }
}

function isInFence(text: string, cursor: number): boolean {
  return text.slice(0, cursor).split("\n").filter((line) => FENCE_PATTERN.test(line)).length % 2 === 1
}

/** Applies the edit like typing: one undo step, and the field's `input` event reaches React. */
function applyEdit(field: HTMLTextAreaElement, { from, to, insert, caret }: TextEdit) {
  if (from === to && insert === "") return
  field.setSelectionRange(from, to)
  // Deprecated, but the only way that keeps the textarea's own undo history; absent in test DOMs
  const isTyped = typeof document.execCommand === "function" && document.execCommand(insert === "" ? "delete" : "insertText", false, insert)
  if (!isTyped) {
    field.setRangeText(insert, from, to, "end")
    field.dispatchEvent(new Event("input", { bubbles: true }))
  }
  field.setSelectionRange(caret, caret)
}

/** Handles Enter, Tab and Shift+Tab of a markdown textarea inside a list. True: the key was taken. */
export function handleListKey(event: KeyboardEvent<HTMLTextAreaElement>): boolean {
  const field = event.currentTarget
  const { value, selectionStart: cursor, selectionEnd } = field
  const isPlain = !event.ctrlKey && !event.metaKey && !event.altKey && !event.nativeEvent.isComposing
  if (!isPlain || field.readOnly || cursor !== selectionEnd || isInFence(value, cursor)) return false
  const edit = event.key === "Enter" ? listEnter(value, cursor) : event.key === "Tab" ? listTab(value, cursor, event.shiftKey) : null
  if (!edit) return false
  event.preventDefault()
  applyEdit(field, edit)
  return true
}
