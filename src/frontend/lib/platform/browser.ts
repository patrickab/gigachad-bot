// The browser platform, and the Web API helpers the desktop platform shares with it.
// - `notify` goes through the Web Notification API; in the desktop app the notification plugin's shim backs it. The
//   shim's notifications have no `close` and never fire `onclick`: there a repeat is not replaced and a click does nothing
// - `pickFiles` uses the webview's file chooser (WebKitGTK shows the GTK dialog in the app)
import type { NotificationDetails, Platform } from "./index"

/** The notifications shown under each tag, to replace and close them. */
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

/** Close the notification shown under `tag`, if any. */
export function closeWebNotification(tag: string): void {
  shownNotifications.get(tag)?.close?.()
  shownNotifications.delete(tag)
}

/** Show a notification through the Web Notification API; skipped when refused, absent or obsolete by then. */
export async function notifyThroughWebApi(title: string, { body, tag, onClick, isObsolete }: NotificationDetails): Promise<void> {
  if (!(await isNotificationAllowed()) || isObsolete()) return
  closeWebNotification(tag)
  const notification = new Notification(title, { body, tag })
  shownNotifications.set(tag, notification)
  notification.onclick = () => {
    window.focus()
    onClick()
    closeWebNotification(tag)
  }
}

/** Open the file chooser and resolve with the chosen files, none when cancelled. */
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
  hasFeature: () => true,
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
