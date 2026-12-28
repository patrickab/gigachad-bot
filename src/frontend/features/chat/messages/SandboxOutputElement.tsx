// Renders one sandbox output of a chat tool run: a Plotly figure, an image, text or a link to the file.
"use client"

import { memo, type ReactNode } from "react"
import { Download, FileText } from "lucide-react"
import { sandboxAssetUrl } from "@/lib/client"
import type { PlotFigure, SandboxOutputRecord } from "@/lib/domain/types"
import { FileImage } from "@/components/content/MissingFile"
import { PlotElement } from "@/components/content/PlotElement"
import { baseName } from "@/lib/paths"

/** Vendor MIME type, since Plotly registers none. */
const PLOTLY_MEDIA_TYPE = "application/vnd.plotly.v1+json"

interface SandboxOutputElementProps {
  output: SandboxOutputRecord
}

/** Null when the JSON is malformed. */
function parsePlotFigure(text: string): PlotFigure | null {
  try {
    return JSON.parse(text) as PlotFigure
  } catch {
    return null
  }
}

function AssetLink({ assetPath, tone, children }: { assetPath: string; tone: string; children: ReactNode }) {
  return (
    <a
      href={sandboxAssetUrl(assetPath)}
      target="_blank"
      rel="noopener noreferrer"
      className={`flex items-center gap-2 ${tone} underline decoration-divider-strong`}
    >
      {children}
    </a>
  )
}

function SandboxOutputElementInner({ output }: SandboxOutputElementProps) {
  const mediaTypes = Object.keys(output.mime_bundle)

  if (mediaTypes.includes(PLOTLY_MEDIA_TYPE) && output.text) {
    const figure = parsePlotFigure(output.text)
    if (figure) return <PlotElement figure={figure} />
  }

  const image = mediaTypes.find((t) => t.startsWith("image/"))
  if (image) {
    const ref = output.mime_bundle[image]
    return <FileImage src={sandboxAssetUrl(ref.asset_path)} name={output.title ?? baseName(ref.asset_path)} alt={output.title ?? "Sandbox output"} className="max-w-full rounded-lg" />
  }

  if (mediaTypes.includes("application/pdf")) {
    const ref = output.mime_bundle["application/pdf"]
    return (
      <AssetLink assetPath={ref.asset_path} tone="text-sm text-ink">
        <FileText className="h-3.5 w-3.5" aria-hidden="true" />
        {output.title ?? "Open PDF"}
      </AssetLink>
    )
  }

  if (output.text && (mediaTypes.includes("text/markdown") || mediaTypes.includes("text/plain"))) {
    return <p className="whitespace-pre-wrap text-sm text-ink-muted">{output.text}</p>
  }

  const first = mediaTypes[0]
  const ref = first ? output.mime_bundle[first] : null
  if (!ref) return null
  return (
    <AssetLink assetPath={ref.asset_path} tone="text-[10px] text-ink-faint">
      <Download className="h-3 w-3" aria-hidden="true" />
      {output.title ?? first} · {ref.size_bytes} bytes
    </AssetLink>
  )
}

export const SandboxOutputElement = memo(SandboxOutputElementInner)