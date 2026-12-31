---
# What a subagent of an app thread gets (`spawn_subagent`, genai-host `src/tools/subagents.ts`), beside the owner's global
# place file: the way to its models and the lock that keeps its worktree still. The call names its built-in tools and model, the code its system prompt. It gets no tool
# server and hides agent-factory's extension, so it starts no subagents itself, and pruning, which a single task does not need.
name: subagent
# Role files need them; a subagent runs on the harness of its parent and the model of its call
defaults:
  harness: pi-bare
  model: anthropic/claude-opus-5-5
harness:
  pi-bare:
    extensions:
      - ../genai-host/extensions/gateway-provider.ts
      # Stands in for the hidden extension of agent-factory: nothing syncs, lands or releases the worktree while it works
      - ../packages/agent-factory/src/pi/workspace-turn-extension.ts
      # Last: it undoes what the user's Vibe extension marks
      - ../packages/completion-bridge/src/pi/apiCreditsExtension.ts
hide:
  harness:
    pi-bare:
      extensions:
        - ~/.pi/agent/factory/releases/current/src/pi/index.ts
        - ~/.pi/agent/git/github.com/patrickab/pi-context-prune/index.ts
---
