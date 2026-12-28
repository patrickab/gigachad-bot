// The models of a preview, whose calls run on one cheap model until somebody picks another: its menus show what runs
// instead of what is stored.
"use client"

import { useQuietResource } from "@/hooks/useResource"
import { pickPreviewModel, previewModelsResource } from "@/lib/client"
import { gatewayModelId } from "@/lib/models"

/** Number of the latest pick: the answer to an earlier one may arrive after it and lacks it. */
let latestPick = 0

export interface PreviewModelMenu {
  /** The gateway id that runs when the model with the gateway id `requested` is asked for. */
  runs: (requested: string) => string
  /** Select `model` through `select`, in a preview once the preview may run it. A pick that did not reach the preview still selects: the menu keeps showing what runs. */
  pick: (model: string, select: () => void) => void
}

/** How a model menu shows and picks models; outside a preview both are the plain selection. */
export function usePreviewModels(): PreviewModelMenu {
  const isPreview = Boolean(process.env.NEXT_PUBLIC_BASE_PATH)
  const models = useQuietResource(previewModelsResource, isPreview)
  return {
    runs: (requested) => (models && !models.picked.includes(gatewayModelId(requested)) ? models.model : requested),
    pick: (model, select) => {
      if (!isPreview) return select()
      const number = ++latestPick
      void pickPreviewModel(model)
        .then((models) => {
          if (number === latestPick) previewModelsResource.set(models)
        })
        .catch(() => {})
        .finally(select)
    },
  }
}
