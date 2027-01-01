// Edits one changed file of a diff in Neovim against HEAD, following changes made to it on disk.
import { useCallback, useRef, useState } from "react"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { fetchRootDiffContent, loadFileViewerText, writeRootFile } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { useNeovimTerminal, type NeovimDocument } from "@/features/editor/NeovimEditor"

/** `saveOpenDocument(saveId)` saves the edited file. `onReturn` runs when the editor closes. */
export function useDiffNeovim(root: string, saveId: string, onReturn: () => void) {
  const [editing, setEditing] = useState<NeovimDocument | null>(null)
  const [openingPath, setOpeningPath] = useState<string | null>(null)
  const [editError, setEditError] = useState("")
  // As last read or written, so the echo of this editor's own save is not pushed back
  const diskText = useRef<string | null>(null)
  const session = useNeovimTerminal(editing, async (text, _path, base) => {
    if (!editing) throw new Error("No file selected")
    const stored = await writeRootFile(editing.path, text, base) ?? text
    diskText.current = stored
    setEditError("")
    setEditing((current) => current?.key === editing.key ? { ...current, content: stored } : current)
    return stored
  }, () => {
    setEditing(null)
    setEditError("")
    onReturn()
  })

  useSavesOnMove(saveId, async () => {
    if (!editing) return true
    try {
      await session.saveUnsaved(editing.path)
      return true
    } catch (error) {
      setEditError(errorMessage(error, "The text could not be saved, so the diff stays open"))
      return false
    }
  })

  const openEditor = useCallback(async (filePath: string) => {
    setOpeningPath(filePath)
    setEditError("")
    try {
      const contents = await fetchRootDiffContent(root, filePath)
      const path = `${root}/${filePath}`
      diskText.current = contents.content
      setEditing({ key: path, path, filename: baseName(path), ...contents })
    } catch (error) {
      setEditError(errorMessage(error, "Cannot edit this file"))
    } finally {
      setOpeningPath(null)
    }
  }, [root])
  const editFile = useCallback((path: string) => void openEditor(path), [openEditor])
  const clearEditError = useCallback(() => setEditError(""), [])

  useFollowFiles(editing ? [editing.path] : [], (path) => {
    void loadFileViewerText(path).then((text) => {
      if (text === diskText.current) return
      diskText.current = text
      session.send({ type: "set_content", content: text, path })
      setEditing((current) => current?.path === path ? { ...current, content: text } : current)
    }).catch(() => {})
  })

  return { editing, openingPath, editError, clearEditError, editFile, session }
}
