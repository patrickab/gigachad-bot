// The canvas's add menu: pages, images, PDFs, documents, architectures and canvases to place on it.
"use client"

import { useRef, useState, type ReactNode } from "react"
import { FileType, ImageIcon, Network, Pencil, PenLine, Plus, SquarePen, X } from "lucide-react"
import { isDiagramPath, isPlotPath, visualTitle } from "@/components/content/visualFiles"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import type { useMenuPopover } from "@/components/ui/MenuPopover"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useQuietResource } from "@/hooks/useResource"
import { deleteDocument, notesResource, projectDocumentsResource } from "@/lib/client"
import type { ProjectDocument } from "@/lib/domain/projects"
import { isDiskPath } from "@/lib/paths"
import { CanvasFailureLine, type CanvasFailure } from "../canvasFailures"

/** A list while it loads. */
const NO_DOCUMENTS: ProjectDocument[] = []

const ITEM = "flex w-full items-center gap-2 px-3 py-1.5 text-left text-[11px] text-ink-muted hover:text-ink hover:bg-hover transition-colors truncate"

interface CanvasAddMenuProps {
  /** Opened without its Escape handling, so that Escape leaves a rename first. */
  popover: ReturnType<typeof useMenuPopover>
  slug?: string
  depth: number
  /** Path of the `.canvas` file being edited — kept out of the canvas picker so a canvas can't embed itself. */
  docPath?: string
  onAddPage: () => void
  onAddImage: (path: string) => void
  onAddPdf: (path: string) => void
  onAddDocument: (path: string) => void
  onAddArchitecture: () => void
  onAddNewCanvas: () => void
  onAddCanvasFile: (path: string) => void
  onRenameDocument: (path: string, name: string) => void
  /** The menu's own failed action, shown while it is open. */
  failure: CanvasFailure | null
  onDismissFailure: () => void
  /** A deleted file's attachments go once the delete commits, also when the file was only unlinked. */
  onDocumentDeleted: (path: string) => void
}

function Section({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <>
      <div className="mx-2 my-1 border-t border-divider/50" />
      {title && <div className="px-3 py-0.5 text-[9px] text-ink-faint uppercase tracking-wider">{title}</div>}
      {children}
    </>
  )
}

function FileButton({ icon, name, onClick }: { icon: ReactNode; name: string; onClick: () => void }) {
  return (
    <button onClick={onClick} className={ITEM}>
      {icon}
      <span className="truncate">{name}</span>
    </button>
  )
}

/**
 * The toolbar's "+" popover: pages, project images/PDFs/documents, an architecture window and canvases.
 * It shows the shared list of the project's documents, or of the loose notes, so the sidebar and every menu agree. Only the outermost
 * editor offers other canvases, so a canvas window can hold a file without handing out more.
 * Documents (generated tool artifacts included) are renamed and deleted in place: a rename moves the file, canvases and chats follow its new path.
 */
export function CanvasAddMenu({ popover, slug, depth, docPath, onAddPage, onAddImage, onAddPdf, onAddDocument, onAddArchitecture, onAddNewCanvas, onAddCanvasFile, onRenameDocument, failure, onDismissFailure, onDocumentDeleted }: CanvasAddMenuProps) {
  const { ref: menuRef, open, toggle, close } = popover
  const docs = useQuietResource(slug ? projectDocumentsResource(slug) : notesResource, open) ?? NO_DOCUMENTS
  const globalDocs = useQuietResource(notesResource, open && slug !== undefined) ?? NO_DOCUMENTS
  const [renamingPath, setRenamingPath] = useState<string | null>(null)
  const cancelRename = useRef(false)
  const renameInputRef = useRef<HTMLInputElement>(null)
  // The rename input owns Escape while open: cancel it without closing an enclosing overlay.
  useEscapeLayer(() => { cancelRename.current = true; renameInputRef.current?.blur() }, renamingPath !== null)
  const { schedule: scheduleDelete, pending: deletePending } = useUndoDelete()
  const deleteKey = (path: string) => `canvas-document:${slug ?? ""}:${path}`

  const images = slug ? docs.filter((d) => d.mime.startsWith("image/")) : []
  const pdfs = slug ? docs.filter((d) => d.mime === "application/pdf") : []
  const documents = docs.filter((d) => d.path.endsWith(".md") || d.path.endsWith(".plot.json")).filter((d) => !deletePending(deleteKey(d.path)))
  // Loose notes are listed whole outside a project already
  const globalVisuals = slug ? globalDocs.filter(({ path }) => isPlotPath(path) || isDiagramPath(path)) : []
  // A canvas window collaborates on a stored canvas, one on disk would never load
  const canvases = slug && depth === 0 ? docs.filter((d) => d.path.endsWith(".canvas") && !isDiskPath(d.path) && d.path !== docPath) : []

  /** Every pick closes the menu; renaming and deleting keep it open. */
  const pick = (action: () => void) => () => { action(); close() }

  const renameDocumentRow = (path: string, currentName: string, nextName: string) => {
    setRenamingPath(null)
    if (cancelRename.current) { cancelRename.current = false; return }
    const name = nextName.trim()
    if (!name || name === currentName) return
    onRenameDocument(path, name)
  }

  // The row hides during its undo window; the file and its attachments go once the delete commits.
  const deleteDocumentRow = ({ path, name }: ProjectDocument) => {
    scheduleDelete(deleteKey(path), name, async () => {
      await deleteDocument(slug ?? "", path)
      onDocumentDeleted(path)
    })
  }

  return (
    <div className="relative" ref={menuRef}>
      <button aria-label="Add to canvas"
        onClick={toggle}
        className="flex items-center gap-1 rounded px-2 py-1 text-[10px] font-medium text-ink-muted hover:text-ink hover:bg-hover transition-colors"
      >
        <Plus className="h-3 w-3" />
      </button>
      {open && (
        <div className="absolute top-full left-0 mt-1 z-10 rounded-lg border border-divider bg-surface shadow-[var(--shadow-lg)] py-1 min-w-[160px] max-h-[60vh] overflow-y-auto">
          {/* Stays in view while the list scrolls, and takes the menu's width instead of widening it */}
          {failure && <CanvasFailureLine failure={failure} onDismiss={onDismissFailure} className="sticky top-0 w-0 min-w-full" />}
          <button onClick={pick(onAddPage)} className={ITEM}>Page</button>
          {images.length > 0 && (
            <Section title="Images">
              {images.map((img) => <FileButton key={img.path} icon={<ImageIcon className="h-3 w-3 shrink-0 text-ink-faint" />} name={img.name} onClick={pick(() => onAddImage(img.path))} />)}
            </Section>
          )}
          {pdfs.length > 0 && (
            <Section title="PDFs">
              {pdfs.map((pdf) => <FileButton key={pdf.path} icon={<FileType className="h-3 w-3 shrink-0 text-ink-faint" />} name={pdf.name} onClick={pick(() => onAddPdf(pdf.path))} />)}
            </Section>
          )}
          {documents.length > 0 && (
            <Section title="Documents">
              {documents.map((docItem) => (
                <div key={docItem.path} className="flex items-center gap-1 pr-2 hover:bg-hover transition-colors">
                  {renamingPath === docItem.path ? (
                    <div className="flex min-w-0 flex-1 items-center gap-2 px-3 py-1.5">
                      <FileType className="h-3 w-3 shrink-0 text-ink-faint" />
                      <input
                        ref={renameInputRef}
                        autoFocus
                        defaultValue={docItem.name}
                        aria-label={`New name for ${docItem.name}`}
                        className="min-w-0 flex-1 bg-transparent text-[11px] text-ink outline-none"
                        onBlur={(e) => renameDocumentRow(docItem.path, docItem.name, e.currentTarget.value)}
                        onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur() }}
                      />
                    </div>
                  ) : (
                    <button
                      onClick={pick(() => onAddDocument(docItem.path))}
                      className="flex min-w-0 flex-1 items-center gap-2 px-3 py-1.5 text-left text-[11px] text-ink-muted hover:text-ink transition-colors"
                    >
                      <FileType className="h-3 w-3 shrink-0 text-ink-faint" />
                      <span className="truncate">{docItem.name}</span>
                    </button>
                  )}
                  <button
                    onClick={() => setRenamingPath(docItem.path)}
                    aria-label={`Rename ${docItem.name}`}
                    className="rounded p-0.5 text-ink-faint hover:text-ink transition-colors shrink-0"
                  >
                    <Pencil className="h-3 w-3" />
                  </button>
                  <button
                    onClick={() => deleteDocumentRow(docItem)}
                    aria-label={`Delete ${docItem.name}`}
                    className="rounded p-0.5 text-ink-faint hover:text-danger transition-colors shrink-0"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              ))}
            </Section>
          )}
          {globalVisuals.length > 0 && (
            <Section title="Global">
              {globalVisuals.map(({ path, name }) => <FileButton key={path} icon={<FileType className="h-3 w-3 shrink-0 text-ink-faint" />} name={visualTitle(name)} onClick={pick(() => onAddDocument(path))} />)}
            </Section>
          )}
          <Section>
            {slug ? (
              <FileButton icon={<Network className="h-3 w-3 shrink-0 text-ink-faint" />} name="Architecture" onClick={pick(onAddArchitecture)} />
            ) : (
              // An architecture belongs to a project; say how to get one instead of hiding the entry.
              <div className="flex items-center gap-2 px-3 py-1.5 text-[11px] text-ink-faint">
                <Network className="h-3 w-3 shrink-0" />
                <span>Architecture: open a project canvas</span>
              </div>
            )}
          </Section>
          <Section title="Canvases">
            <FileButton icon={<SquarePen className="h-3 w-3 shrink-0 text-ink-faint" />} name="New canvas" onClick={pick(onAddNewCanvas)} />
            {canvases.map((cv) => <FileButton key={cv.path} icon={<PenLine className="h-3 w-3 shrink-0 text-ink-faint" />} name={cv.name} onClick={pick(() => onAddCanvasFile(cv.path))} />)}
          </Section>
        </div>
      )}
    </div>
  )
}
