// A file to look at on the phone, following it on disk: a PDF with touch zoom, image and HTML as such, other text rendered.
"use client"

import dynamic from "next/dynamic"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { kindOf } from "@/lib/paths"
import { interactionPainted } from "@/lib/perf"
import { PdfFileView } from "./PdfFileView"

const LazyFilePreview = dynamic(
  () => import("@/features/editor/RootFileView").then((module) => ({ default: module.FilePreview })),
  { ssr: false, loading: () => <LoadingPlaceholder /> },
)

/** A file page can be the first page of an app start. */
const markAppReady = () => interactionPainted("app_load", "ready")

export function FileReader({ path, title }: { path: string; title: string }) {
  return kindOf(path) === "pdf" ? <PdfFileView path={path} /> : <LazyFilePreview path={path} title={title} onShown={markAppReady} />
}
