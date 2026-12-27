// Reads tool-call records into the payload each renderer needs; the one place that knows tool names and their detail keys.
// - An unknown name (an older saved chat) yields `generic`, never an error
// - Used by `features/chat` (renderers, attachments) and `lib/chatTurn.ts`, hence it lives in `lib/`
import type { PlotFigure, SandboxToolResultRecord, ToolCallRecord, ToolSource } from "@/lib/domain/types"

/** A call's detail once its name has been read. `sources` cites what it read, `plot` carries a
 *  figure, `diagram` Mermaid, `mindmap` markdown, `workspace` a sandbox run,
 * and `generic` catches a name this build no longer knows (an older saved chat). */
type ToolPayload =
  | { family: "sources"; sources: ToolSource[]; costs: number | null }
  | { family: "plot"; figure: PlotFigure | null; figureAsset: string | null; imageAsset: string | null; draft: number | null; brief: string | null; script: string | null; title: string | null; isUnseen: boolean }
  | { family: "diagram"; mermaid: string | null }
  | { family: "mindmap"; content: string | null }
  | { family: "workspace"; sandbox: SandboxToolResultRecord | null }
  | { family: "generic" }

/** The only place a tool name is read. Another citing tool joins the `sources` case. */
export function toolPayload(call: ToolCallRecord): ToolPayload {
  const detail = call.detail
  switch (call.name) {
    case "web_search":
    case "web_fetch":
    case "deep_research":
      return {
        family: "sources",
        sources: call.sources ?? [],
        costs: typeof detail?.costs === "number" ? detail.costs : null,
      }
    case "show_plot":
    case "sandbox_plot":
      return {
        family: "plot",
        figure: detail?.figure && typeof detail.figure === "object" ? detail.figure : null,
        figureAsset: detail?.figureAsset ?? null,
        imageAsset: detail?.imageAsset ?? null,
        draft: detail?.draft ?? null,
        brief: detail?.brief ?? null,
        script: detail?.script ?? null,
        title: detail?.title ?? null,
        isUnseen: detail?.isUnseen === true,
      }
    case "diagram":
      return { family: "diagram", mermaid: typeof detail?.mermaid === "string" ? detail.mermaid : null }
    case "mindmap":
      return { family: "mindmap", content: typeof detail?.mindmap === "string" ? detail.mindmap : null }
    case "workspace_agent":
      return { family: "workspace", sandbox: call.sandbox ?? null }
    default:
      return { family: "generic" }
  }
}
