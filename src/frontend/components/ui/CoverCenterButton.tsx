// Lets what lies in the left sidebar take the center's place, and gives it back.
"use client"

import type { ComponentType } from "react"
import { Maximize2, Minimize2, type LucideIcon } from "lucide-react"
import { useStore } from "@/hooks/useStore"
import { leftCover } from "./center"

/** Not there while the sidebar holds a list. `button` draws it in the look of its bar. */
export function CoverCenterButton({ button: Button }: { button: ComponentType<{ icon: LucideIcon; label: string; onClick: () => void }> }) {
  const cover = useStore(leftCover)
  if (!cover) return null
  return <Button icon={cover.isCovering ? Minimize2 : Maximize2} label={cover.isCovering ? "Show the center again" : "Show only this"} onClick={() => cover.setCovering(!cover.isCovering)} />
}
