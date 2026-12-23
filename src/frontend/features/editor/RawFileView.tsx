// Shows an image or PDF from its raw file URL, the way the file finder previews them.
// - A file that does not load shows the shared missing state (`MissingFile`)
import { LazyPdfViewer } from "@/components/content/LazyPdfViewer"
import { FileImage } from "@/components/content/MissingFile"
import { fileViewerRawUrl } from "@/lib/client"
import { baseName } from "@/lib/paths"

/** Image and PDF render from the raw file URL, the way the file finder previews them. */
export function RawFileView({ path, kind }: { path: string; kind: "image" | "pdf" }) {
  if (kind === "pdf") return <div className="min-h-0 flex-1"><LazyPdfViewer key={path} url={fileViewerRawUrl(path)} /></div>
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto p-4">
      <FileImage src={fileViewerRawUrl(path)} name={baseName(path)} className="max-h-full max-w-full rounded border border-divider object-contain" />
    </div>
  )
}
