// The fuzzy ranking of paths, on the cases the host's file search shares.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import { fuzzyPathScore, rankByScore } from "@/lib/fuzzy"
import cases from "./fuzzyCases.json"

describe("fuzzyPathScore", () => {
  it.each(cases)("$name", ({ query, ranked, refused }) => {
    const paths = [...refused, ...ranked].reverse()

    expect(rankByScore(paths, (path) => fuzzyPathScore(path, query))).toEqual(ranked)
  })
})
