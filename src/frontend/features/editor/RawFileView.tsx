// Shows an image or PDF from its raw file URL, the way the file finder previews them.
// - Follows the file on disk: a change is read again, a PDF keeps its scroll position
// - A file that does not load shows the shared missing state (`MissingFile`)
import { useState } from "react"
import { LazyPdfViewer } from "@/components/content/LazyPdfViewer"
import { FileImage } from "@/components/content/MissingFile"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { fileViewerRawUrl } from "@/lib/client"
import { baseName } from "@/lib/paths"

/** Image and PDF render from the raw file URL, the way the file finder previews them. `onShown` runs once the image or a page is drawn. */
export function RawFileView({ path, kind, onShown }: { path: string; kind: "image" | "pdf"; onShown?: () => void }) {
  const [version, setVersion] = useState(0)
  useFollowFiles([path], () => setVersion(Date.now()))
  const url = fileViewerRawUrl(path, version)
  if (kind === "pdf") return <div className="min-h-0 flex-1"><LazyPdfViewer key={path} url={url} documentKey={path} onPageRendered={onShown} /></div>
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto p-4">
      <FileImage src={url} name={baseName(path)} onLoad={onShown} className="max-h-full max-w-full rounded border border-divider object-contain" />
    </div>
  )
}
