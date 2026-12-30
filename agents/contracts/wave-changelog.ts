/** What a wave's orchestrator hands over once the wave is reviewed: its changelog entry, its commit message and its summary for the user. */
import { obj, opt, str, type Static } from "harness-bridge/schema";
import { LANDING_COMMIT } from "./commit-message.ts";
import type { AgentContract } from "./contract.ts";

const WAVE_CHANGELOG_SCHEMA = obj({
  entry: str({ description: "The changelog entry as markdown, nothing else; \"\" when the repository keeps no changelog" }),
  summary: opt(str({ description: "The summary for the user, only when the message asks for it" })),
  commit: opt(LANDING_COMMIT),
});

export type WaveChangelog = Static<typeof WAVE_CHANGELOG_SCHEMA>;

export const WAVE_CHANGELOG: AgentContract<WaveChangelog> = {
  name: "wave_changelog",
  description: "Hand over the changelog entry of the reviewed wave. Call it as the last thing you do.",
  schema: WAVE_CHANGELOG_SCHEMA,
};
