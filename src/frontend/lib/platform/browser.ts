// The browser platform, and the notifications and file chooser it shares with the desktop platform.
import type { NotificationDetails, Platform } from "./index"

/** By tag. */
const shownNotifications = new Map<string, Notification>()
let permissionRequest: Promise<NotificationPermission> | null = null

/** Whether notifications may show, asking once while the user has not decided. */
async function isNotificationAllowed(): Promise<boolean> {
  if (typeof Notification === "undefined") return false
  if (Notification.permission === "default") {
    permissionRequest ??= Notification.requestPermission().finally(() => { permissionRequest = null })
    await permissionRequest
  }
  return Notification.permission === "granted"
}

export function closeWebNotification(tag: string): void {
  // The desktop app's stand-in for `Notification` has no `close`
  shownNotifications.get(tag)?.close?.()
  shownNotifications.delete(tag)
}

export async function notifyThroughWebApi(title: string, { body, tag, onClick, isObsolete }: NotificationDetails): Promise<void> {
  if (!(await isNotificationAllowed()) || isObsolete()) return
  closeWebNotification(tag)
  const notification = new Notification(title, { body, tag })
  shownNotifications.set(tag, notification)
  // Never fired in the desktop app
  notification.onclick = () => {
    window.focus()
    onClick()
    closeWebNotification(tag)
  }
}

export function pickFilesThroughInput(options?: { multiple?: boolean; accept?: string }): Promise<File[]> {
  return new Promise((resolve) => {
    const input = document.createElement("input")
    input.type = "file"
    input.multiple = options?.multiple ?? false
    if (options?.accept) input.accept = options.accept
    input.onchange = () => resolve(Array.from(input.files ?? []))
    input.oncancel = () => resolve([])
    input.click()
  })
}

export const browserPlatform: Platform = {
  kind: "browser",
  serverOrigin: () => null,
  setServerOrigin: async () => {
    throw new Error("The browser talks to its own server: only the desktop app chooses a server origin")
  },
  mode: () => {
    throw new Error("Only the desktop app has a prod or dev mode")
  },
  setMode: async () => {
    throw new Error("Only the desktop app has a prod or dev mode")
  },
  openExternal: async (url) => {
    window.open(url, "_blank", "noopener,noreferrer")
  },
  notify: notifyThroughWebApi,
  closeNotification: closeWebNotification,
  pickFiles: pickFilesThroughInput,
}
