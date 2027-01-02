// Edits one changed file of a diff in Neovim against HEAD, following its renames and the changes made to it on disk.
import { useCallback, useEffect, useState } from "react"
import { TEXT_CODEC, useRootFileDocument } from "@/hooks/useRootFileDocument"
import { fetchRootDiffContent, onFileMove, writeRootFile } from "@/lib/client"
import { baseName, relativeIn } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { useNeovimTerminal } from "@/features/editor/NeovimEditor"

export interface EditedDiffFile {
  /** Absolute, follows renames. */
  path: string
  /** The file's text when it was opened. */
  openedText: string
  headText: string
}

/** Which file of the checkout `root` is edited. `editFile` takes a path in `root`. */
export function useEditedDiffFile(root: string) {
  const [edited, setEdited] = useState<EditedDiffFile | null>(null)
  const [openingPath, setOpeningPath] = useState<string | null>(null)
  const [editError, setEditError] = useState("")

  useEffect(() => onFileMove(({ from, to }) => {
    setEdited((current) => current?.path === from ? { ...current, path: to } : current)
  }), [])

  const openEditor = useCallback(async (filePath: string) => {
    setOpeningPath(filePath)
    setEditError("")
    try {
      const { content, base_content } = await fetchRootDiffContent(root, filePath)
      setEdited({ path: `${root}/${filePath}`, openedText: content, headText: base_content })
    } catch (error) {
      setEditError(errorMessage(error, "Cannot edit this file"))
    } finally {
      setOpeningPath(null)
    }
  }, [root])
  const editFile = useCallback((path: string) => void openEditor(path), [openEditor])
  const clearEditError = useCallback(() => setEditError(""), [])
  const stopEditing = useCallback(() => {
    setEdited(null)
    setEditError("")
  }, [])

  const editedPath = edited && relativeIn(root, edited.path)
  return { edited, editedPath, openingPath, editError, setEditError, clearEditError, editFile, stopEditing }
}

export interface DiffNeovimOptions {
  file: EditedDiffFile
  /** `saveOpenDocument(saveId)` saves the file. */
  saveId: string
  /** Gets why that failed, and "" after the next save. */
  onSaveError: (message: string) => void
  /** `:q` in Neovim. */
  onQuit: () => void
}

/** The Neovim session of `file`, which ends when this unmounts: mount it once per edit, a rename keeps it. */
export function useDiffNeovim({ file: { path, openedText, headText }, saveId, onSaveError, onQuit }: DiffNeovimOptions) {
  // Stays through a rename: another key would end the session
  const [sessionKey] = useState(path)
  const { value: content, saveFromNeovim } = useRootFileDocument({
    path, codec: TEXT_CODEC, blankWhenMissing: false, followsRename: true, initialText: openedText,
    write: async (text, base) => {
      const stored = await writeRootFile(path, text, base)
      onSaveError("")
      return stored
    },
    onFollowed: (text, changedPath) => { session.send({ type: "set_content", content: text, path: changedPath }) },
  })
  const session = useNeovimTerminal(
    { key: sessionKey, path, filename: baseName(path), content, base_content: headText },
    (text, _path, base) => saveFromNeovim(text, base),
    onQuit,
  )

  useSavesOnMove(saveId, async () => {
    try {
      await session.saveUnsaved(path)
      return true
    } catch (error) {
      onSaveError(errorMessage(error, "The text could not be saved, so the diff stays open"))
      return false
    }
  })

  return session
}
