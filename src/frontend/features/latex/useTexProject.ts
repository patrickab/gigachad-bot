// The LaTeX project of a file: its folder, its root, or the candidate roots when it has none.
"use client"

import { useCallback, useEffect, useState } from "react"
import { useLatestRequest } from "@/hooks/useLatestRequest"
import { chooseTexRoot, loadTexProject } from "@/lib/client"
import type { TexProject } from "@/lib/domain/latex"
import { errorMessage } from "@/lib/utils"

/**
 * The project stays while another `path` or `reload()` reads again, so a buffer switch never blanks the workbench.
 * `choose(root)` writes the root into the file at `path` and throws when that fails.
 */
export function useTexProject(path: string) {
  const [project, setProject] = useState<TexProject | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  // A read in flight when the user chooses a root must not undo the choice
  const { run } = useLatestRequest()

  useEffect(() => {
    void run(
      loadTexProject(path),
      (loaded) => {
        setProject(loaded)
        setError(null)
      },
      (cause) => setError(errorMessage(cause, "Could not read this LaTeX project")),
    )
  }, [path, attempt, run])

  const reload = useCallback(() => setAttempt((count) => count + 1), [])

  const choose = useCallback(async (root: string) => {
    await run(chooseTexRoot(path, root), setProject)
  }, [path, run])

  return { project, error, reload, choose }
}
