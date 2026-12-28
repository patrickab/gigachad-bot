// The model and prompt config every tab shares.
"use client"

import { useResource, useResourceState } from "@/hooks/useResource"
import { saveModelDefaults, saveModelProviders, saveModelTabOrder, modelsResource, promptsResource } from "@/lib/client"
import type { ModelsResponse } from "@/lib/domain/types"

const NO_PROMPTS: Record<string, string> = {}

/** The response of `save` becomes every tab's models. */
function sharingModels<A extends unknown[]>(save: (...args: A) => Promise<ModelsResponse>) {
  return async (...args: A) => modelsResource.set(await save(...args))
}

const modelSaves = {
  saveModelProviders: sharingModels(saveModelProviders),
  saveModelTabOrder: sharingModels(saveModelTabOrder),
  saveModelDefaults: sharingModels(saveModelDefaults),
}

export function useChatConfig() {
  const { value: models = null, error: modelLoadError } = useResourceState("Models", modelsResource)
  const prompts = useResource("Prompts", promptsResource) ?? NO_PROMPTS
  return { ...modelSaves, models, modelLoadError, prompts }
}
