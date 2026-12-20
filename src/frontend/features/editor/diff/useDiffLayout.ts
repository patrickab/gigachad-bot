import { useEffect, useState, type RefObject } from "react"
import { useUserSetting } from "@/lib/settings/userSettings"

export const LAYOUTS = ["unified", "split", "auto"] as const

const SPLIT_MIN_WIDTH = 1100

/** The per-user `diff_layout` setting, with auto resolved from the pane's width. */
export function useDiffLayout(container: RefObject<HTMLElement | null>) {
  const [layout, choose] = useUserSetting("diff_layout")
  const [wide, setWide] = useState(false)
  useEffect(() => {
    const element = container.current
    if (!element || typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(([entry]) => setWide(entry!.contentRect.width >= SPLIT_MIN_WIDTH))
    observer.observe(element)
    return () => observer.disconnect()
  }, [container])
  return { layout, choose, split: layout === "split" || (layout === "auto" && wide) }
}
