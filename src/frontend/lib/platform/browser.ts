// The browser platform, and the Web API helpers the desktop platform shares with it.
// - `notify` goes through the Web Notification API; in the desktop app the notification plugin's shim backs it
// - `pickFiles` uses the webview's file chooser (WebKitGTK shows the GTK dialog in the app)
import type { Platform } from "./index"

/** Show a notification through the Web Notification API, asking for permission once; skipped when refused or absent. */
export async function notifyThroughWebApi(title: string, options?: { body?: string; tag?: string }): Promise<void> {
  if (typeof Notification === "undefined") return
  const permission = Notification.permission === "default" ? await Notification.requestPermission() : Notification.permission
  if (permission !== "granted") return
  new Notification(title, options)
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
  pickFiles: pickFilesThroughInput,
}
