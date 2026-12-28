// The level the selector shows for a chosen one, on the cases the model gateway shares.
import { describe, expect, it } from "vitest"
import { effectiveReasoningEffort } from "@/features/settings/ReasoningSelector"
import sharedCases from "../../../../../packages/completion-bridge/test/reasoningLevelCases.json"

describe("effectiveReasoningEffort", () => {
  it.each(sharedCases)("uses $used like the gateway for $chosen when $offered is offered", ({ offered, chosen, used }) => {
    expect(effectiveReasoningEffort(offered, chosen)).toBe(used)
  })
})
