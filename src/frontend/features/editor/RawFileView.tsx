// Shows an image or PDF file and follows its changes on disk.
import { useState } from "react"
import { LazyPdfViewer } from "@/components/content/LazyPdfViewer"
import { FileImage } from "@/components/content/MissingFile"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { fileViewerRawUrl } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { cancelInteraction, interactionPainted } from "@/lib/perf"

/** `onShown` is called once the image or a page is drawn, `onLoadFailed` only for an image that could not be read. */
export function RawFileView({ path, kind, onShown, onLoadFailed }: { path: string; kind: "image" | "pdf"; onShown?: () => void; onLoadFailed?: () => void }) {
  const [version, setVersion] = useState(0)
  useFollowFiles([path], () => setVersion(Date.now()))
  const url = fileViewerRawUrl(path, version)
  const markShown = () => {
    interactionPainted("open_file", "shown", { key: path })
    onShown?.()
  }
  const markFailed = () => {
    cancelInteraction("open_file")
    onLoadFailed?.()
  }
  if (kind === "pdf") return <div className="min-h-0 flex-1"><LazyPdfViewer key={path} url={url} documentKey={path} onPageRenderSettled={markShown} /></div>
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto p-4" onErrorCapture={markFailed}>
      <FileImage src={url} name={baseName(path)} onLoad={markShown} className="max-h-full max-w-full rounded border border-divider object-contain" />
    </div>
  )
}
