// Ends the `open_file` measurement of a view that shows the file at `path`: painted once its text shows, cancelled when it fails to load.
"use client"

import { useEffect } from "react"
import { cancelInteraction, interactionPainted } from "@/lib/perf"

export function useFileOpening(path: string, isShown: boolean, hasFailed: boolean): void {
  useEffect(() => {
    if (hasFailed) cancelInteraction("open_file")
    else if (isShown) interactionPainted("open_file", "shown", { key: path })
  }, [hasFailed, isShown, path])
}
