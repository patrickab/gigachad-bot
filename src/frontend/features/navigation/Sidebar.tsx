// The app sidebar's frame, always mounted: the panel, the file mount dialog and the re-reads of a tab switch.
// - Collapsed it costs next to nothing: `SidebarBody`, which reads and shows everything, mounts on the first opening. Once
//   the panel is shut again it is hidden, not unmounted: its state and scroll position stay, its effects and subscriptions end
// - `cover` fills the panel in the body's place, which stands still meanwhile as if shut; the head stays above both unless the cover brings its own
// - What must work with the sidebar closed belongs here, not in the body (dialogs, `useActivationReads`)
"use client"

import { Activity, memo, useEffect, useRef, useState, type ComponentProps, type ReactNode } from "react"
import { SidePanel } from "@/components/ui/SidePanel"
import { SidebarHead } from "@/components/ui/snap-view/SidebarView"
import { useOffersSidebar } from "@/components/ui/SidebarTakeover"
import { useHostAccess } from "@/contexts/SettingsContext"
import { TabContext, useTab, type TabContextValue } from "@/contexts/TabContext"
import { addFileRoot, cloneFileRoot } from "@/lib/client"
import { FileMountPicker } from "./FileMountPicker"
import { SidebarBody, type SidebarBodyProps } from "./SidebarBody"
import { useSidebar } from "./SidebarContext"
import { mountThen, useActivationReads } from "./useCodeMounts"

interface SidebarContentProps {
  mode: "visible" | "hidden"
  collapsed: boolean
  frontTab: TabContextValue
  body: ComponentProps<typeof SidebarBody>
}

/**
 * The body, standing still while the sidebar is collapsed.
 *
 * - React renders hidden content again on every change, so collapsed it gets no new props, only the switch to hidden
 * - The front tab comes as a prop: a context would reach the hidden body on every tab switch
 */
const SidebarContent = memo(function SidebarContent({ mode, frontTab, body }: SidebarContentProps) {
  return <Activity mode={mode}>
    <TabContext.Provider value={frontTab}><SidebarBody {...body} /></TabContext.Provider>
  </Activity>
}, (previous, next) => next.collapsed && previous.mode === next.mode)

export function Sidebar({ cover, coverHasHead = false, ...props }: SidebarBodyProps & { cover?: ReactNode; coverHasHead?: boolean }) {
  const { collapsed, toggleCollapsed, width, setWidth } = useSidebar()
  const hostAccess = useHostAccess()
  const frontTab = useTab()
  const tabId = frontTab.tab.id
  const panel = useRef<HTMLElement>(null)
  const [content, setContent] = useState<"unopened" | "visible" | "hidden">(collapsed ? "unopened" : "visible")
  if (!collapsed && content !== "visible") setContent("visible")
  const [fileMountPickerOpen, setFileMountPickerOpen] = useState(false)
  useActivationReads(tabId)
  useOffersSidebar()
  // A row that switched tabs keeps no focus, so Tab and Space act on the tabs again, as when each tab's own sidebar went inert
  useEffect(() => {
    const focused = document.activeElement
    if (focused instanceof HTMLElement && panel.current?.contains(focused)) focused.blur()
  }, [tabId])

  const isCovered = Boolean(cover)
  return <>
    <SidePanel ref={panel} side="left" open={!collapsed} width={width} onWidthChange={setWidth} label="Sidebar" className="z-10"
      onShut={() => setContent((current) => current === "visible" ? "hidden" : current)}>
      {content !== "unopened" && !coverHasHead && <SidebarHead hasTools={hostAccess} onCollapse={toggleCollapsed} />}
      {content !== "unopened" && <SidebarContent mode={isCovered ? "hidden" : content} collapsed={collapsed || isCovered} frontTab={frontTab}
        body={{ ...props, onAddFileMount: () => setFileMountPickerOpen(true) }} />}
      {cover}
    </SidePanel>
    <FileMountPicker open={fileMountPickerOpen} onClose={() => setFileMountPickerOpen(false)}
      onConfirm={(path) => mountThen(() => addFileRoot(path))} onClone={(url) => mountThen(() => cloneFileRoot(url))} />
  </>
}
