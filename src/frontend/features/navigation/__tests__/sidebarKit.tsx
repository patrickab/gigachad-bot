// What the sidebar's tests share: the sidebar with idle props, and a drag from one element to another.
import type { ComponentProps } from "react"
import { fireEvent } from "@testing-library/react"
import { Sidebar as SidebarFrame } from "@/features/navigation/Sidebar"

const IDLE_PROPS: ComponentProps<typeof SidebarFrame> = {
  onProjectSelect: () => {}, saveProjectDocuments: () => null, onProjectRenamed: () => {}, onNewChat: () => {}, onItemOpen: () => {},
  renderSettings: () => null, workbenches: [], activeQaIndex: null,
}

/** The sidebar with idle props for those a test leaves out. */
export const Sidebar = (props: Partial<ComponentProps<typeof SidebarFrame>>) => <SidebarFrame {...IDLE_PROPS} {...props} />

/** Drag `source` onto `target`, which reads what the drag start wrote. */
export function dragOnto(source: Element, target: Element) {
  const payload = new Map<string, string>()
  const dataTransfer = {
    get types() { return [...payload.keys()] },
    setData: (type: string, value: string) => { payload.set(type, value) },
    getData: (type: string) => payload.get(type) ?? "",
  }
  fireEvent.dragStart(source, { dataTransfer })
  fireEvent.dragOver(target, { dataTransfer })
  fireEvent.drop(target, { dataTransfer })
}
