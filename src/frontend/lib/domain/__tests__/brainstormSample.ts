// The published brainstorm sample, narrowed by the parser as in the app, for the tests.
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { Brainstorm } from "../brainstorm"
import { parseFactoryAnswer } from "../factoryAnswers"

function sampleBrainstorm(): Brainstorm {
  const parsed = parseFactoryAnswer("brainstorm.get", ANSWER_SAMPLES["brainstorm.get"])
  if (!parsed.ok) throw new Error(parsed.problem)
  return parsed.answer
}

export const SAMPLE_BRAINSTORM = sampleBrainstorm()
