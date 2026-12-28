// The phone's files page `/m/files`: the mounted folders and projects, with `?path=` one folder, with `?project=` one
// project's documents.
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { FilesHome, FolderScreen, ProjectScreen } from "@/features/mobile/files/FileBrowser"

function FilesPageBody() {
  const params = useSearchParams()
  const path = params.get("path")
  const project = params.get("project")
  if (path) return <FolderScreen key={path} path={path} />
  if (project) return <ProjectScreen key={project} slug={project} />
  return <FilesHome />
}

export default function MobileFilesPage() {
  return <Suspense><FilesPageBody /></Suspense>
}
