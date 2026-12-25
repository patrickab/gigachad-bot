// The "Add to view" picker of a saved architecture view.
"use client"

import { useMemo } from "react"
import { ListPlus } from "lucide-react"
import type { ArchitectureElement, ArchitectureViewNode } from "@/lib/domain/architecture"
import { ArchitectureButton, ArchitectureMenu, ArchitectureMenuItem } from "./ArchitectureMenu"

const INDENT_BASE_PX = 8
const INDENT_STEP_PX = 12

// Adds to a saved view from the whole model, grouped by the file declaring each
// element. "Add all" frames a file's systems with everything inside them.
export function ArchitectureViewPicker({ elements, shown, onInclude, iconOnly }: {
  elements: ArchitectureElement[]
  shown: ArchitectureViewNode[]
  onInclude: (elements: string[], descendants: boolean) => void
  /** Shows the trigger without its text, where room is short. */
  iconOnly: boolean
}) {
  const groups = useMemo(() => {
    const visible = new Set(shown.map((node) => node.id))
    const byFile = new Map<string, ArchitectureElement[]>()
    for (const element of elements) {
      if (!element.file) continue
      byFile.set(element.file, [...(byFile.get(element.file) ?? []), element])
    }
    return [...byFile.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([file, declared]) => {
      const here = new Set(declared.map((element) => element.id))
      return {
        file,
        roots: declared.filter((element) => !element.parent || !here.has(element.parent)).map((element) => element.id),
        rows: declared.sort((a, b) => a.id.localeCompare(b.id)).map((element) => ({ element, depth: element.id.split(".").length - 1, visible: visible.has(element.id) })),
      }
    })
  }, [elements, shown])
  return (
    <ArchitectureMenu
      label="Add to view" align="left"
      trigger={(open, toggle) => <ArchitectureButton icon={ListPlus} label="Add to view" iconOnly={iconOnly} onClick={toggle} aria-haspopup="menu" aria-expanded={open} />}
    >
      {(close) => {
        const include = (ids: string[], descendants: boolean) => { onInclude(ids, descendants); close() }
        return <div className="max-h-80 w-64 max-w-full overflow-y-auto">
          {groups.length === 0 && <p className="px-2 py-1.5 text-xs text-ink-subtle">Nothing to add yet: create an architecture file first.</p>}
          {groups.map((group) => (
            <div key={group.file} className="py-0.5">
              <div className="flex items-center gap-2 pl-2">
                <span className="min-w-0 flex-1 truncate text-xs text-ink-faint">{group.file}</span>
                <ArchitectureMenuItem className="w-auto shrink-0" onClick={() => include(group.roots, true)}>Add all</ArchitectureMenuItem>
              </div>
              {group.rows.map(({ element, depth, visible }) => (
                <ArchitectureMenuItem key={element.id} disabled={visible} onClick={() => include([element.id], false)} style={{ paddingLeft: INDENT_BASE_PX + depth * INDENT_STEP_PX }}>
                  <span className="min-w-0 flex-1 truncate">{element.title}</span>
                  <span className="shrink-0 text-xs text-ink-faint">{visible ? "shown" : element.kind}</span>
                </ArchitectureMenuItem>
              ))}
            </div>
          ))}
        </div>
      }}
    </ArchitectureMenu>
  )
}
