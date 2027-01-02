// Commented passages of a followed document: what another tab, showing another text, stores about them.
import { act, render } from "@testing-library/react"
import { expect, it } from "vitest"
import { addComment, commentsFor } from "../commentStore"
import { anchorAt } from "../passage"
import { Passages } from "../Passages"

const RECIPIENT = "document:/a.md"
const STORAGE_KEY = `gigachad:comments:${RECIPIENT}`

const afterSearch = () => act(() => new Promise((resolve) => setTimeout(resolve, 400)))

it("leaves the place another tab found as long as its own finding is unchanged", async () => {
  const root = document.body.appendChild(document.createElement("div"))
  root.textContent = "They jump far."
  addComment(RECIPIENT, { document: { key: "/a.md", name: "/a.md", isReadable: true }, anchor: anchorAt(root.textContent, 0, 14), text: "They jump far.", lines: null, note: "how far?" })
  render(<Passages root={root} recipient={RECIPIENT} documentKey="/a.md" read={() => null} />)
  await afterSearch()

  const elsewhere = commentsFor(RECIPIENT).map((comment) => ({ ...comment, isChanged: true }))
  localStorage.setItem(STORAGE_KEY, JSON.stringify(elsewhere))
  act(() => { window.dispatchEvent(new StorageEvent("storage", { key: STORAGE_KEY })) })
  await afterSearch()

  expect(commentsFor(RECIPIENT)).toMatchObject([{ isChanged: true }])
})
