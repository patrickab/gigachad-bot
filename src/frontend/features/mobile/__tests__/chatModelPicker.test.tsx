// The phone's model picker in a preview: it shows the preview's cheap model until the user picks another.
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import type { ModelsResponse } from "@/lib/domain/types"
import { ChatModelPicker } from "../chat/ChatModelPicker"

const previewApi = vi.hoisted(() => ({ fetchPreviewModels: vi.fn(), pickPreviewModel: vi.fn() }))
vi.mock("@/lib/client/api", () => previewApi)

const CHEAP = "mistral/deepseek"
const LOCAL = "ollama/gemma4:31b-cloud"
const catalog: ModelsResponse = {
  ollama: [LOCAL],
  providers: [{ label: "Pi", provider_id: "litellm_proxy", source: "pi", models: [CHEAP] }],
  defaults: { small_model: LOCAL, vision_model: LOCAL },
  tab_order: [],
  unavailable: [],
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_BASE_PATH", "/preview/8135")
  previewApi.fetchPreviewModels.mockReset().mockResolvedValue({ model: CHEAP, picked: [] })
  previewApi.pickPreviewModel.mockReset().mockResolvedValue({ model: CHEAP, picked: [LOCAL] })
})
afterEach(() => { vi.unstubAllEnvs() })

it("shows the preview's cheap model until a model, also one of Ollama, is picked", async () => {
  const onChange = vi.fn()
  render(<ChatModelPicker catalog={catalog} current={LOCAL} onChange={onChange} />)
  fireEvent.click(await screen.findByRole("button", { name: `Model: ${CHEAP}` }))
  fireEvent.click(screen.getByRole("button", { name: /gemma4/ }))
  await waitFor(() => expect(onChange).toHaveBeenCalledWith(LOCAL))
  expect(previewApi.pickPreviewModel).toHaveBeenCalledWith(LOCAL)
  expect(await screen.findByRole("button", { name: /^Model: .*gemma4/ })).toBeTruthy()
})
