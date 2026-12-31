// The repo map's page of a file or directory as Markdown, with the node each line names.
import { directoryId, STATE_LABELS } from "@/lib/repo-map/nodes"
import type { DirectoryPage, FileInterface, FileState, NodePage } from "@/lib/domain/repoMap"

interface MarkdownLine {
  text: string
  /** The node the line names. */
  nodeId?: string
}

/** Lines under a heading, or without one at the top. */
interface Section {
  heading?: string
  lines: MarkdownLine[]
}

export interface NodePageMarkdown {
  text: string
  /** Node ids by 0-based line number. */
  nodeIdsByLine: ReadonlyMap<number, string>
}

interface NodeEntry {
  id: string
  summary?: string | null
  state?: FileState
}

const NOTE_LISTS = [["Consumes", "consumes"], ["Provides", "provides"], ["Invariants", "invariants"], ["State", "state"], ["Facts", "facts"]] as const

const textLines = (text: string): MarkdownLine[] => text.trim().split("\n").map((line) => ({ text: line }))

function nodeSection(heading: string, entries: readonly NodeEntry[]): Section {
  const lines = entries.map(({ id, summary, state }) => {
    const mark = state && state !== "current" ? ` (${STATE_LABELS[state].toLowerCase()})` : ""
    return { text: `- ${id}${mark}${summary ? `: ${summary}` : ""}`, nodeId: id }
  })
  return { heading, lines }
}

function interfaceSection(interfaces: readonly FileInterface[] = []): Section {
  const lines = interfaces.map(({ name, kind, description, importedBy }) => {
    const importers = importedBy.length === 1 ? "1 importer" : `${importedBy.length} importers`
    return { text: `- \`${name}\` (${kind}, ${importers})${description ? `: ${description}` : ""}` }
  })
  return { heading: "Interfaces", lines }
}

function directorySections({ full, interfaces }: DirectoryPage): Section[] {
  if (!full) return []
  return [
    { lines: textLines(full.overview?.text ?? "This directory has no overview yet.") },
    nodeSection("Directories", full.subdirectories.map(({ path, summary, state }) => ({ id: directoryId(path), summary, state }))),
    nodeSection("Files", full.files.map(({ path, summary, status }) => ({ id: path, summary, state: status.state }))),
    nodeSection("Imports from", full.importsFrom.map((path) => ({ id: directoryId(path) }))),
    nodeSection("Imported by", full.importedBy.map((path) => ({ id: directoryId(path) }))),
    interfaceSection(interfaces),
  ]
}

function fileSections({ full, interfaces, summary }: Exclude<NodePage, DirectoryPage>): Section[] {
  const note = full?.note
  const noteLists = note ? NOTE_LISTS.map(([heading, key]) => ({ heading, lines: note[key].map((line) => ({ text: `- ${line}` })) })) : []
  return [
    { lines: textLines(note?.summary ?? summary ?? "This file has no note yet.") },
    { lines: note?.description ? textLines(note.description) : [] },
    ...noteLists,
    nodeSection("Imports", (full?.imports ?? []).map((id) => ({ id }))),
    nodeSection("Imported by", (full?.importedBy ?? []).map((id) => ({ id }))),
    interfaceSection(interfaces),
  ]
}

const BLANK_LINE: MarkdownLine = { text: "" }

function sectionLines({ heading, lines }: Section): MarkdownLine[] {
  if (lines.length === 0) return []
  return [BLANK_LINE, ...(heading ? [{ text: `## ${heading}` }, BLANK_LINE] : []), ...lines]
}

export function nodePageMarkdown(repository: string, page: NodePage): NodePageMarkdown {
  const isDirectory = page.kind === "directory"
  const id = isDirectory ? directoryId(page.path) : page.path
  const sections = isDirectory ? directorySections(page) : fileSections(page)
  const lines = [{ text: `# ${id === "/" ? repository : id}` }, ...sections.flatMap(sectionLines)]
  return {
    text: lines.map(({ text }) => text).join("\n"),
    nodeIdsByLine: new Map(lines.flatMap(({ nodeId }, index) => nodeId === undefined ? [] : [[index, nodeId]])),
  }
}
