// Only what needs the user is marked for the fade while typing to spare, in every kind of dot.
import { render } from "@testing-library/react"
import { expect, it } from "vitest"
import { StatusDot } from "@/components/ui/StatusDot"
import { StateDot } from "@/features/factory/panel/planGraph/StateDot"
import { SessionDot } from "@/components/ui/SessionDot"

it.each([
  ["a session's question", <SessionDot key="dot" state="needsYou" />, true],
  ["a working session", <SessionDot key="dot" state="working" />, false],
  ["a merging session", <SessionDot key="dot" state="merging" />, false],
  ["a plan that waits for the owner", <StateDot key="dot" tone="owner" />, true],
  ["a blocked task", <StateDot key="dot" tone="blocked" />, false],
  ["a failure", <StatusDot key="dot" tone="error" />, true],
  ["a choice of the user", <StatusDot key="dot" tone="decision" />, true],
  ["a merge", <StatusDot key="dot" tone="landing" />, false],
])("tells whether %s needs the user", (_case, dot, needsUser) => {
  const { container } = render(dot)
  expect(container.querySelector("[data-needs-user]") !== null).toBe(needsUser)
})
