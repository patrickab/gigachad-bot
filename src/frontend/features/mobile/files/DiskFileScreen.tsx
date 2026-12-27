// One file of a mounted folder on the phone (`/m/file?path=`): image, PDF and HTML as such, text rendered with its source to edit
// beside it. For a file on disk its agent button begins a session in the file's folder with the file named.
"use client"

import Link from "next/link"
import { useState } from "react"
import { Bot } from "lucide-react"
import { useResourceOnMount } from "@/hooks/useResource"
import { rootTreeKey, rootTreeResource } from "@/lib/client"
import { baseName, dirName, isDiskPath, isInside, kindOf, relativeIn, shortPath } from "@/lib/paths"
import { MobileScreen } from "../MobileScreen"
import { ICON_BUTTON, Segments, useShownSurface } from "../ui"
import { FILES_HREF, folderHref, newSessionHref } from "../routes"
import { FileReader } from "./FileReader"
import { SourceEditor } from "./SourceEditor"

type FileView = "read" | "edit"

export function DiskFileScreen({ path }: { path: string }) {
  const [view, setView] = useState<FileView>("read")
  const { value: roots } = useResourceOnMount(rootTreeResource(rootTreeKey()))
  const folder = roots?.find((root) => isInside(path, root.path))?.path ?? dirName(path)
  const kind = kindOf(path)
  const isText = isDiskPath(path) && kind !== "image" && kind !== "pdf"
  // Its content's paint is marked by the views that draw it
  useShownSurface("document", { isReady: false })
  return (
    <MobileScreen title={baseName(path)} subtitle={shortPath(dirName(path))} back={isDiskPath(path) ? folderHref(dirName(path)) : FILES_HREF} actions={isDiskPath(path) &&
      <Link href={newSessionHref({ kind: "agent", repo: folder, text: `${relativeIn(folder, path)}: ` })} aria-label="Ask an agent about this file" className={ICON_BUTTON}><Bot className="h-5 w-5" aria-hidden="true" /></Link>
    }>
      <div className="flex h-full flex-col">
        {isText && <Segments label="File view" value={view} onChange={setView} options={[{ value: "read", label: "Read" }, { value: "edit", label: "Edit" }]} />}
        <div className="flex min-h-0 flex-1 flex-col">
          {view === "edit" && isText ? <SourceEditor key={path} path={path} /> : <FileReader path={path} title={baseName(path)} />}
        </div>
      </div>
    </MobileScreen>
  )
}
