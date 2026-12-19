// Saves a generated file (PDF, Markdown) to the user's device, in the browser and in the desktop app alike.
// - The object URL is revoked only after the download started: WebKit (the desktop app's webview) reads it
//   asynchronously, an immediate revoke can leave it nothing to save

const REVOKE_DELAY_MS = 1000

/** Save `blob` as `fileName` through an object URL: the `download` attribute of a cross-origin link is ignored. */
export function saveBlob(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob)
  const anchor = Object.assign(document.createElement("a"), { href: url, download: fileName })
  document.body.append(anchor)
  anchor.click()
  anchor.remove()
  setTimeout(() => URL.revokeObjectURL(url), REVOKE_DELAY_MS)
}
