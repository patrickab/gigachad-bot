// The diff's layout, unified or split, as the user chose it.
import { useLayoutEffect, useState, type RefObject } from "react"
import { useUserSetting } from "@/lib/settings/userSettings"

export const LAYOUTS = ["unified", "split", "auto"] as const

const SPLIT_MIN_WIDTH = 1100

function contentWidth(element: HTMLElement): number {
  const { paddingLeft, paddingRight } = getComputedStyle(element)
  return element.clientWidth - (parseFloat(paddingLeft) || 0) - (parseFloat(paddingRight) || 0)
}

/** `split` is null until the pane is measured, before the first paint: lines drawn earlier would be drawn twice. */
export function useDiffLayout(container: RefObject<HTMLElement | null>) {
  const [layout, choose] = useUserSetting("diff_layout")
  const [isWide, setWide] = useState<boolean | null>(null)
  useLayoutEffect(() => {
    const element = container.current
    if (!element) return
    const measure = () => {
      const width = contentWidth(element)
      // Hidden it measures 0 and keeps the layout it had
      setWide((current) => width > 0 || current === null ? width >= SPLIT_MIN_WIDTH : current)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [container])
  return { layout, choose, split: layout === "auto" ? isWide : layout === "split" }
}
