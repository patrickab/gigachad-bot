// What the button of a thread's live notice does: run a command of the thread, or open a page in a new browser tab.
import type { NoticeAction } from "@/lib/client"

export function runNoticeAction(action: NoticeAction, runCommand: (name: string, args: string) => void): void {
  if (action.kind === "command") runCommand(action.name, action.args ?? "")
  else window.open(action.url, "_blank", "noopener,noreferrer")
}
