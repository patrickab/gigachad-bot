// The app sidebar's frame, always mounted. Its content mounts on the first opening and rests while the sidebar is collapsed,
// so what must also work then (dialogs, the reads of a tab switch) belongs here.
"use client"

import { Activity, memo, useCallback, useEffect, useRef, useState, type ComponentProps, type ReactNode } from "react"
import { SidePanel } from "@/components/ui/SidePanel"
import { cn } from "@/lib/utils"
import { SidebarHead } from "@/components/ui/snap-view/SidebarView"
import { useOffersSidebar } from "@/components/ui/SidebarTakeover"
import { useHostAccess } from "@/contexts/SettingsContext"
import { TabContext, useTab, type TabContextValue } from "@/contexts/TabContext"
import { addFileRoot, cloneFileRoot } from "@/lib/client"
import { FileMountPicker } from "./FileMountPicker"
import { SidebarBody, type SidebarBodyProps } from "./SidebarBody"
import { useSidebar } from "./SidebarContext"
import { changeMounts, useActivationReads } from "./useCodeMounts"

interface SidebarContentProps {
  mode: "visible" | "hidden"
  collapsed: boolean
  frontTab: TabContextValue
  body: ComponentProps<typeof SidebarBody>
}

/** The body, which does not render again while the sidebar is collapsed. The front tab is a prop, as a context would still reach it. */
const SidebarContent = memo(function SidebarContent({ mode, frontTab, body }: SidebarContentProps) {
  return <Activity mode={mode}>
    <TabContext.Provider value={frontTab}><SidebarBody {...body} /></TabContext.Provider>
  </Activity>
}, (previous, next) => next.collapsed && previous.mode === next.mode)

/** `cover` fills the panel in the content's place, below the sidebar's head unless it brings its own (`coverHasHead`). */
export function Sidebar({ cover, coverHasHead = false, ...props }: SidebarBodyProps & { cover?: ReactNode; coverHasHead?: boolean }) {
  const { collapsed, toggleCollapsed, width, setWidth, maxWidth, isCoveringCenter, isJoined } = useSidebar()
  const hostAccess = useHostAccess()
  const frontTab = useTab()
  const tabId = frontTab.tab.id
  const panel = useRef<HTMLElement>(null)
  const [content, setContent] = useState<"unopened" | "visible" | "hidden">(collapsed ? "unopened" : "visible")
  if (!collapsed && content !== "visible") setContent("visible")
  const [fileMountPickerOpen, setFileMountPickerOpen] = useState(false)
  const openFileMountPicker = useCallback(() => setFileMountPickerOpen(true), [])
  useActivationReads(tabId)
  useOffersSidebar()
  // A row that kept the focus would take the next Tab and Space, which switch tabs and open the tab picker
  useEffect(() => {
    const focused = document.activeElement
    if (focused instanceof HTMLElement && panel.current?.contains(focused)) focused.blur()
  }, [tabId])

  const isCovered = Boolean(cover)
  return <>
    <SidePanel ref={panel} side="left" open={!collapsed} width={width} onWidthChange={setWidth} maxWidth={maxWidth} isJoined={isJoined} movesCenter={!isCoveringCenter} label="Sidebar" className={cn("z-10", isCoveringCenter && "absolute inset-y-0 left-0")}
      onShut={() => setContent((current) => current === "visible" ? "hidden" : current)}>
      {content !== "unopened" && !coverHasHead && <SidebarHead hasTools={hostAccess} onCollapse={toggleCollapsed} />}
      {content !== "unopened" && <SidebarContent mode={isCovered ? "hidden" : content} collapsed={collapsed || isCovered} frontTab={frontTab}
        body={{ ...props, onAddFileMount: openFileMountPicker }} />}
      {cover}
    </SidePanel>
    <FileMountPicker open={fileMountPickerOpen} onClose={() => setFileMountPickerOpen(false)}
      onConfirm={(path) => changeMounts(() => addFileRoot(path))} onClone={(url) => changeMounts(() => cloneFileRoot(url))} />
  </>
}
