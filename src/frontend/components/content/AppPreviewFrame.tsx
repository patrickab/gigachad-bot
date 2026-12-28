// Frames a running preview of an app, filling the column it stands in.
"use client"

import type { Ref } from "react"

export function AppPreviewFrame({ title, src, ref }: { title: string; src: string; ref?: Ref<HTMLIFrameElement> }) {
  return (
    <iframe
      ref={ref}
      title={title}
      src={src}
      // Popups leave the sandbox: the browser blocks sign-in pages with a Cross-Origin-Opener-Policy (claude.ai's) in it
      sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox allow-downloads"
      allow="fullscreen"
      className="min-h-0 w-full flex-1 border-0 bg-paper"
    />
  )
}
