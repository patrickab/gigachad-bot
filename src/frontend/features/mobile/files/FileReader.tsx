// A file to look at on the phone, following it on disk: a PDF with touch zoom, image and HTML as such, other text rendered.
"use client"

import dynamic from "next/dynamic"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { kindOf } from "@/lib/paths"
import { PdfFileView } from "./PdfFileView"

const LazyFilePreview = dynamic(
  () => import("@/features/editor/RootFileView").then((module) => ({ default: module.FilePreview })),
  { ssr: false, loading: () => <LoadingPlaceholder /> },
)

export function FileReader({ path, title }: { path: string; title: string }) {
  return kindOf(path) === "pdf" ? <PdfFileView path={path} /> : <LazyFilePreview path={path} title={title} />
}
