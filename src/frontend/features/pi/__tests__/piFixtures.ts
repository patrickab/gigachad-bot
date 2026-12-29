// What the pi tests give the coding-agent tab besides the thread backend: the props of its model picker.
export const PI_MODEL_PROPS = {
  models: { ollama: [], providers: [], defaults: { small_model: "", vision_model: "" }, tab_order: [], unavailable: [] },
  onProvidersChange: async () => {}, onDefaultsChange: async () => {}, placement: "below" as const,
}
