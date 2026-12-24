// Which dollars in a text are formulas and which are prices or code.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { escapeCurrencyDollars as esc } from "@/components/content/markdown/math"

describe("escapeCurrencyDollars", () => {
  it("escapes currency", () => {
    expect(esc("costs $5 and $10")).toBe("costs \\$5 and \\$10")
    expect(esc("$5")).toBe("\\$5")
    expect(esc("pay $ 5 now")).toBe("pay \\$ 5 now")
  })
  it("keeps math", () => {
    expect(esc("$x^2$")).toBe("$x^2$")
    expect(esc("a $a+b$ b, $$\\int x$$")).toBe("a $a+b$ b, $$\\int x$$")
    expect(esc("\\(x\\) and $y$")).toBe("\\(x\\) and $y$")
  })
  it("rejects a closing dollar before a digit or after a space", () => {
    expect(esc("$x$5")).toBe("\\$x\\$5")
    expect(esc("$x $")).toBe("\\$x \\$")
  })
  it("handles mixed lines", () => {
    expect(esc("$x$ costs $5")).toBe("$x$ costs \\$5")
    expect(esc("$x^2$ is not $5 or $10")).toBe("$x^2$ is not \\$5 or \\$10")
  })
  it("leaves escaped dollars", () => {
    expect(esc("\\$5 and \\$10")).toBe("\\$5 and \\$10")
  })
  it("does not pair across paragraphs", () => {
    expect(esc("$5\n\nand $x$")).toBe("\\$5\n\nand $x$")
  })
  it("leaves code unchanged", () => {
    expect(esc("`$5 and $10` $5")).toBe("`$5 and $10` \\$5")
    expect(esc("```\n$5 and $10\n```\n$3")).toBe("```\n$5 and $10\n```\n\\$3")
    expect(esc("~~~\n$5\n~~~")).toBe("~~~\n$5\n~~~")
  })
})

it("leaves text between HTML tags", () => {
  expect(esc("<td>$5 and $10</td> $5")).toBe("<td>$5 and $10</td> \\$5")
})

describe("escapeCurrencyDollars closing rule", () => {
  it("keeps shell variables as text", () => {
    const notice = '$ bash -c exec "$HOME/git/gigachad-bot/redeploy.sh" landed gigachad "$FACTORY_REPO" "$FACTORY_BRANCH" "$FACTORY_COMMIT"'
    expect(esc(notice)).toBe(notice.replaceAll("$", "\\$"))
  })
  it("rejects a closing dollar before a letter or underscore", () => {
    expect(esc("$n$th")).toBe("\\$n\\$th")
    expect(esc("$a$_b")).toBe("\\$a\\$_b")
  })
  it("keeps math and prices", () => {
    expect(esc("$24 and $30")).toBe("\\$24 and \\$30")
    expect(esc("$\\int f$")).toBe("$\\int f$")
    expect(esc("$x^2$, done")).toBe("$x^2$, done")
    expect(esc("`$HOME` and $5")).toBe("`$HOME` and \\$5")
  })
})
