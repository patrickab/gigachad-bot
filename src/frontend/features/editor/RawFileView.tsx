// Shows an image or PDF file and follows its changes on disk, loading it again only when its content changed.
import { useEffect, useRef, useState } from "react"
import { LazyPdfViewer } from "@/components/content/LazyPdfViewer"
import { FileImage } from "@/components/content/MissingFile"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { fileViewerRawETag, fileViewerRawUrl } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { cancelInteraction, interactionPainted } from "@/lib/perf"

/** A failed request counts as no ETag, so the file is loaded again. */
const askETag = (path: string) => fileViewerRawETag(path).catch(() => null)

/** `onShown` is called once the image or a page is drawn, `onLoadFailed` only for an image that could not be read. */
export function RawFileView({ path, kind, onShown, onLoadFailed }: { path: string; kind: "image" | "pdf"; onShown?: () => void; onLoadFailed?: () => void }) {
  const [version, setVersion] = useState(0)
  // A promise, so that a report compares with an answer still on its way
  const latestETag = useRef<Promise<string | null>>(Promise.resolve(null))
  useEffect(() => {
    latestETag.current = askETag(path)
  }, [path])
  // Reports also come for unchanged files: when a watch starts and after a reconnect
  useFollowFiles([path], async () => {
    const previousETag = latestETag.current
    latestETag.current = askETag(path)
    const [before, now] = await Promise.all([previousETag, latestETag.current])
    if (now === null || now !== before) setVersion(Date.now())
  })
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
