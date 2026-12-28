/** The figures namespace: `figures.export`, the factory's figures as rows for programs (`stats/figures-export.ts`, contract factory-figures-answer). Without a view it is offered to no agent. */
import { opt, str } from "harness-bridge/schema";
import { action, namespace } from "./action.ts";
import { figuresExport } from "../stats/figures-export.ts";

export const FIGURES = namespace({
  name: "figures",
  actions: {
    "figures.export": action({
      summary: "Answer the figures of finished waves and workspace reviews as rows, for programs that keep them",
      help: [
        "- Answers {version, release, at, waves, tasks, agents, reviews, workspaceReviews, gates, messages}: one row per finished wave, per task that left pending, per agent, per review of a wave or its tasks, per review of a workspace, per recorded gate run and per message between agents",
        "- Each figure is the one insights and waves.table answer; dollars and ms, unrounded; null or an absent field: unknown, never 0",
        "- release: the commit of the release that computed the answer, null from a checkout; a wave's launchRelease: the one that ran it",
        "- Keys stay the same in every later export: wave; wave and task; wave and agent; the id of a review, a workspace's review, a gate run and a message",
        "- A message's row changes until it is settled and, for a question, answered. The pools forget a settled one after 30 days",
        "- Refused (invalid): from is no time",
      ].join("\n"),
      params: {
        from: opt(str({ description: "ISO time: only the waves that ended at or after it, with all their rows, and the workspace reviews and gate runs that ended at or after it, whatever their wave; the messages sent, settled or answered since, and all undelivered ones. Default: all" })),
      },
      mutates: false,
      run: (params) => figuresExport(params),
    }),
  },
});
