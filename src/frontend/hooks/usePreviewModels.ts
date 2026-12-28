// The models of a preview, whose calls run on one cheap model until somebody picks another: its menus show what runs
// instead of what is stored.
"use client"

import { useQuietResource } from "@/hooks/useResource"
import { pickPreviewModel, previewModelsResource } from "@/lib/client"
import { gatewayModelId } from "@/lib/models"
import { isPreview } from "@/lib/paths"

/** Number of the latest pick: the answer to an earlier one may arrive after it and lacks it. */
let latestPick = 0

export interface PreviewModelMenu {
  /** The gateway id that runs when the model with the gateway id `requested` is asked for. */
  runs: (requested: string) => string
  /** Calls `select`, in a preview once the preview was told of `model`, also when that failed. */
  pick: (model: string, select: () => void) => void
}

/** Outside a preview, shows and picks models unchanged. */
export function usePreviewModels(): PreviewModelMenu {
  const isInPreview = isPreview()
  const models = useQuietResource(previewModelsResource, isInPreview)
  return {
    runs: (requested) => (models && !models.picked.includes(gatewayModelId(requested)) ? models.model : requested),
    pick: (model, select) => {
      if (!isInPreview) return select()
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
