// What the PDF views show for a document that did not load: the missing state for a 404, else a plain error.
import { MissingFile } from "@/components/content/MissingFile"
import { baseName } from "@/lib/paths"

/** The file's name in an asset URL (its last segment) or a file viewer URL (its `path` parameter). */
function fileNameOfUrl(url: string): string {
  const { pathname, searchParams } = new URL(url, window.location.href)
  return baseName(searchParams.get("path") ?? decodeURIComponent(pathname))
}

/** Whether pdf.js reports the file as gone: its `ResponseException` sets `missing` for a 404. */
function isMissingFileError(error: Error | null): boolean {
  // By name: pdf.js is only loaded with the viewers, its class is not importable here
  return error?.name === "ResponseException" && "missing" in error && error.missing === true
}

/** `error` is what react-pdf's `onLoadError` got for `url`. */
export function PdfLoadFailure({ url, error }: { url: string; error: Error | null }) {
  if (!isMissingFileError(error)) return <>Failed to load PDF file.</>
  return <MissingFile name={fileNameOfUrl(url)} className="flex w-full py-6" />
}
