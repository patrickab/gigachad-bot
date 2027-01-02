// The switches between an editor's source text and its rendered view.
// `ViewPills` floats over the text and shows on hover; without a mouse it stands in a row of its own above it.
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import type { EditorView } from "./useEditorView"

export function ViewPills({ view, onViewChange }: { view: EditorView; onViewChange: (v: EditorView) => void }) {
  return (
    <ViewSwitch
      value={view}
      onChange={onViewChange}
      options={[["edit", "Edit"], ["preview", "Preview"]]}
      className="absolute top-2 left-3 z-10 flex items-center gap-px rounded-md bg-surface/80 backdrop-blur-sm p-0.5 hidden-until-hover hover:opacity-100 transition-opacity [@media(hover:none)]:static [@media(hover:none)]:w-fit [@media(hover:none)]:mx-3 [@media(hover:none)]:mt-2"
      buttonClass="px-2 py-0.5 rounded text-[10px] font-medium transition-colors"
      inactiveClass="text-ink-subtle hover:text-ink"
    />
  )
}

/** The "Show as" switch of tool artifacts. */
export function ShowAsToggle({ view, onViewChange }: { view: EditorView; onViewChange: (v: EditorView) => void }) {
  return (
    <ViewSwitch
      value={view}
      onChange={onViewChange}
      options={[["preview", "Render"], ["edit", "Text"]]}
      className="flex gap-px rounded bg-surface p-px"
      buttonClass="rounded px-1.5 py-px transition-colors"
      inactiveClass="hover:text-ink"
    />
  )
}
