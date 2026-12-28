// Saves a generated file to the user's device, in the browser and in the desktop app alike.

const REVOKE_DELAY_MS = 1000

export function saveBlob(blob: Blob, fileName: string) {
  // An object URL, as the `download` attribute of a cross-origin link is ignored
  const url = URL.createObjectURL(blob)
  const anchor = Object.assign(document.createElement("a"), { href: url, download: fileName })
  document.body.append(anchor)
  anchor.click()
  anchor.remove()
  // WebKit (the desktop app) reads the URL asynchronously: an immediate revoke can leave nothing to save
  setTimeout(() => URL.revokeObjectURL(url), REVOKE_DELAY_MS)
}
