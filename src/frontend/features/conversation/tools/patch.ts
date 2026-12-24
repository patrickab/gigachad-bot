/** The file changes a tool call shows: the diff its result carries, or the replacements its arguments ask for. */
import { parsePatchFiles, type PatchFile, type PatchLine } from "@/lib/diff"
import { isRecord } from "@/lib/utils"

/** The files of a tool's diff text, a unified patch or Pi's display diff; null when it is neither. */
export function parseToolDiff(text: string): PatchFile[] | null {
  const files = parsePatchFiles(text).filter((file) => file.lines.some(isCodeLine))
  return files.length > 0 ? files : parsePiDisplayDiff(text)
}

function isCodeLine({ kind }: PatchLine): boolean {
  return kind !== "hunk" && kind !== "note"
}

/**
 * Pi's display diff (`details.diff` of the `edit` tool), null when the text is not one.
 *
 * - Lines are `<+|-| ><padded line number> <text>`, a skipped gap is ` <padding> ...`
 * - Context lines carry the old line number only, the new one is derived from the running offset
 */
export function parsePiDisplayDiff(text: string): PatchFile[] | null {
  const lines: PatchLine[] = []
  let offset = 0
  for (const line of text.split(/\r?\n/)) {
    if (line === "") continue
    if (/^ +\.\.\.$/.test(line)) {
      lines.push({ kind: "hunk", text: line.trim(), oldNumber: null, newNumber: null })
      continue
    }
    const match = line.match(/^([+\- ]) *(\d+) ?(.*)$/)
    if (!match) return null
    const [, prefix, number, content] = match
    const lineNumber = Number(number)
    if (prefix === "-") {
      lines.push({ kind: "removed", text: content, oldNumber: lineNumber, newNumber: null })
      offset--
    } else if (prefix === "+") {
      lines.push({ kind: "added", text: content, oldNumber: null, newNumber: lineNumber })
      offset++
    } else {
      lines.push({ kind: "context", text: content, oldNumber: lineNumber, newNumber: lineNumber + offset })
    }
  }
  return lines.some(isCodeLine) ? [{ lines }] : null
}

/** How many lines a diff adds and removes. */
export function diffStats(files: readonly PatchFile[]): { added: number; removed: number } {
  const count = (kind: PatchLine["kind"]) => files.reduce((sum, file) => sum + file.lines.filter((line) => line.kind === kind).length, 0)
  return { added: count("added"), removed: count("removed") }
}

/**
 * What an edit call's arguments (`edits: [{ oldText, newText }]`, or one pair directly) replace, without line numbers:
 * shown while the call is written, and for a result without a diff. Null while no text is there yet.
 */
export function editPreview(input: Record<string, unknown>): PatchFile[] | null {
  const lines: PatchLine[] = []
  const add = (kind: "removed" | "added", text: unknown) => {
    if (typeof text !== "string" || text === "") return
    for (const line of text.replace(/\n$/, "").split("\n")) lines.push({ kind, text: line, oldNumber: null, newNumber: null })
  }
  for (const edit of Array.isArray(input.edits) ? input.edits : [input]) {
    if (!isRecord(edit)) continue
    if (lines.length > 0) lines.push({ kind: "hunk", text: "...", oldNumber: null, newNumber: null })
    add("removed", edit.oldText ?? edit.old_string)
    add("added", edit.newText ?? edit.new_string)
  }
  return lines.some(isCodeLine) ? [{ lines }] : null
}
