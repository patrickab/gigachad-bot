// Ends the kernels of notebooks no tab shows any more.
"use client"

import { useEffect } from "react"
import { shutdownKernel, onFileClosed } from "@/lib/client"

/**
 * Shut the kernel of a notebook down when its last tab lets go of it. Mount it once for the app, not in the editor, which can go
 * away while the tab stays.
 */
export function useKernelShutdown(): void {
  useEffect(() => onFileClosed((path) => {
    if (path.endsWith(".ipynb")) shutdownKernel(path).catch(() => {})
  }), [])
}
