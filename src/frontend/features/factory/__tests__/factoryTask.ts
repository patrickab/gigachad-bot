// Factory tasks, waves, scouts and settings as the factory answers them, for the tests.
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { ListedTask } from "agent-factory/answers"
import type { FactoryResolvedSettings, FactoryScout, FactoryTaskDetail, FactoryWave, FactoryWaveDetail, FactoryWaveRow } from "@/lib/domain/factory"

const [SAMPLE_WAVE] = ANSWER_SAMPLES["waves.list"].waves
const [SAMPLE_WAVE_TASK] = SAMPLE_WAVE.tasks

/** A repository's settings with every value resolved. */
export const RESOLVED_SETTINGS: FactoryResolvedSettings = {
  maxRounds: 3,
  fixMinors: false,
  outputReportTokens: 0,
  outputStopTokens: 0,
  models: { cheap: "mistral/deepseek-v4-1-flash-1017", mini: "anthropic/claude-haiku-5-5", small: "anthropic/claude-sonnet-5-5", big: "anthropic/claude-opus-5-5", huge: "anthropic/claude-fable-5-2" },
  roles: { coder: ["small", "big"], reviewer: "big", orchestrator: "huge", scout: "small", architect: "small" },
}

/** A running task in `/git/repo`, whole and its row in one. */
export function factoryTask(id: string, fields: Partial<ListedTask> = {}): FactoryTaskDetail {
  return {
    id, contextHandles: { coder: `coder:${id}`, reviewer: `reviewer:${id}` }, repo: "/git/repo", branch: `factory/${id}`, title: id, tag: "me", plan: null, wave: null, question: null, createdAt: "2026-01-01T00:00:00Z",
    sessionId: `s-${id}`, sessionPath: `/sessions/s-${id}.jsonl`, state: "running", round: 1, reason: "", at: "2026-01-01T00:00:00Z",
    running: true, interrupted: false, actions: ["tasks.cancel", "tasks.message"], settings: null, usage: null, merged: null, silentSince: null, context: null, failure: null, flaky: [],
    origin: null, role: "coder", agents: null, lastMessage: null, review: null, minors: [], notes: [], rounds: [], ...fields,
  }
}

type DetailedWaveTask = FactoryWaveDetail["tasks"][number]

/** A wave's declared task, not started yet. */
export function waveTask(key: string, fields: Partial<DetailedWaveTask> = {}): DetailedWaveTask {
  return {
    ...SAMPLE_WAVE_TASK, id: key, key, title: key, taskId: null, sessionId: null, state: "pending", usage: null, time: 0, context: null, request: "", ...fields,
  }
}

/** A scout sent by session `p1` that has reported. */
export function factoryScout(fields: Partial<FactoryScout> = {}): FactoryScout {
  return {
    id: "sc1", role: "scout", caller: { kind: "session", id: "p1" }, repo: "/git/repo", concern: "Where do sessions live?", questions: [], writes: [],
    length: "normal", mapStore: "repo", plan: null, commit: "0123456789abcdef", agent: { tier: "small", model: "m", thinking: null },
    createdAt: "2026-01-01T00:00:00Z", state: "done", error: null, running: false, interrupted: false, usage: null,
    runningSince: "2026-01-01T00:00:00Z", endedAt: "2026-01-01T00:01:00Z", report: "In genai-host.", reportPath: "/scouts/sc1/report.md",
    written: [], contextHandle: "scout:sc1", ...fields,
  }
}

/** A building wave in `/git/repo` without tasks, whole and its row in one. */
export function factoryWave(id: string, fields: Partial<FactoryWave> = {}): FactoryWave & FactoryWaveRow & Pick<FactoryWaveDetail, "taskReviews" | "contracts"> {
  return {
    ...SAMPLE_WAVE, id, repo: "/git/repo", tag: `p/${id}`, plan: null, title: id, request: "", origin: null, createdAt: "2026-01-01T00:00:00Z",
    stages: [], tasks: [], counts: { total: 0, done: 0 }, usage: null, actions: [], endedAt: null,
    taskReviews: [], contracts: [], ...fields,
  }
}
