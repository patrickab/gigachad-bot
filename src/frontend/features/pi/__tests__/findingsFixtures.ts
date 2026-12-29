// Builders of findings for tests of the findings overview and a finding's page: a list entry, its details and an explanation.
import type { Explanation, FindingDetails, FindingHead } from "@/lib/client"

export const REPORTED = "shop/explorations/reported"
export const SEARCH = "shop/explorations/search"

export const EXPLANATION: Explanation = {
  problem: "Two **saves** overwrite each other.", impact: "Anyone with two tabs.", recommended: 1, recommendation: "It needs no lock.",
  solutions: [{ title: "Lock the row", description: "Take a lock.", effort: "high" }, { title: "Compare versions", description: "Refuse an old save.", effort: "small" }],
}

export function head(number: string, title: string, fields: Partial<FindingHead> = {}): FindingHead {
  return {
    exploration: REPORTED, id: `finding-${number}`, number, category: "bug", impact: "high", title, place: "", gain: null, complexity: null,
    sightings: 1, isOutdated: false, explanationState: "none", explanation: null, closedReason: "", ...fields,
  }
}

/** The details of `finding`, without its explanation unless `fields` has one. */
export function details(finding: FindingHead, fields: Partial<FindingDetails> = {}): FindingDetails {
  const { exploration, id, number, category, impact, title, gain, complexity, explanationState, isOutdated, sightings } = finding
  return {
    exploration, id, number, category, impact, title, gain, complexity, explanationState, isOutdated, sightings, problem: "", evidence: [],
    explanation: null, proposedChange: "", expectedGain: "", addedComplexity: "", task: "", plan: "", ...fields,
  }
}
