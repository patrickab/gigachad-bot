/**
 * Who calls a graph or message action and which brainstorm the call is about (contract graph-agents), from the agent
 * values or the calling session, never from a parameter.
 * - An architect, orchestrator or planner is known by its values, before any session: an orchestrator's call runs with
 *   its supervisor's origin (`onOwnWave` of `factory-tool.ts`)
 * - Such an agent works in the brainstorm its plan belongs to, although its folder may be of another repository
 * Consumes `agentValue` and the plan stores. Provides `actions-graph.ts` and `actions-messages.ts` their caller.
 */
import { primaryOf, type ActionContext } from "./action.ts";
import type { PlanState } from "../answers.ts";
import { AGENT_VALUE, agentValue, type AgentValueName } from "../base/agent-values.ts";
import { FactoryError } from "../base/util.ts";
import type { GraphAuthor } from "../plan/graph-apply.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { planRecordOf } from "../plan/plan-store.ts";

/** The primary checkout of the repository whose brainstorm a call is about, and who calls. */
export type CallingAgent = { repo: string; author: GraphAuthor };

/** A `GraphAuthor` without the architect's run, which only a change of the graph names. */
type CallerIdentity = Exclude<GraphAuthor, { role: "architect" }> | { role: "architect"; plan: string };

/** `repo`: the brainstorm's. */
type FactoryAgent = { repo: string; identity: CallerIdentity };

function requiredValue(name: AgentValueName): string {
  const value = agentValue(name);
  if (value === undefined) throw new FactoryError("refused", `the calling agent lacks its value ${name}`);
  return value;
}

async function planStateOf(store: string): Promise<PlanState> {
  const state = await readPlanState(store);
  if (state === null) throw new FactoryError("not_found", `${store} is no plan store`);
  return state;
}

/** The architect, orchestrator or planner the agent values name; null for any other caller. */
async function factoryAgent(): Promise<FactoryAgent | null> {
  const architectStore = agentValue(AGENT_VALUE.architectPlan);
  if (architectStore !== undefined) {
    const state = await planStateOf(architectStore);
    const { record } = await planRecordOf(state);
    return { repo: state.brainstormRepo, identity: { role: "architect", plan: record.id } };
  }
  const orchestratorStore = agentValue(AGENT_VALUE.orchestratorPlan);
  if (orchestratorStore !== undefined) {
    const { brainstormRepo } = await planStateOf(orchestratorStore);
    return { repo: brainstormRepo, identity: { role: "orchestrator", wave: requiredValue(AGENT_VALUE.orchestratorWave) } };
  }
  const plannerRun = agentValue(AGENT_VALUE.plannerRun);
  if (plannerRun !== undefined) return { repo: requiredValue(AGENT_VALUE.plannerRepo), identity: { role: "planner", run: plannerRun } };
  return null;
}

/** The agent's brainstorm repository; refused for a `repo` that names another one. */
async function ownRepoOf(agent: FactoryAgent, repo: string | undefined, cwd: string | undefined): Promise<string> {
  const isOtherRepo = repo !== undefined && (await primaryOf(repo, cwd)) !== agent.repo;
  if (isOtherRepo) throw new FactoryError("refused", `the ${agent.identity.role} works in ${agent.repo}, whose brainstorm holds its plan`);
  return agent.repo;
}

/** Only the repository: for reads, which need no session. */
export async function brainstormRepoOfCall(repo: string | undefined, { cwd }: ActionContext): Promise<string> {
  const agent = await factoryAgent();
  return agent === null ? primaryOf(repo ?? ".", cwd) : ownRepoOf(agent, repo, cwd);
}

/** `callingAgent` for a call that changes no graph, so it needs no architect's run. */
export async function identifyCaller(repo: string | undefined, { cwd, origin }: ActionContext): Promise<FactoryAgent> {
  const agent = await factoryAgent();
  if (agent !== null) return { repo: await ownRepoOf(agent, repo, cwd), identity: agent.identity };

  const role = agentValue(AGENT_VALUE.agentRole) ?? "supervisor";
  if (role !== "supervisor") throw new FactoryError("refused", `only a supervisor, architect, orchestrator or planner may call this, not the ${role}`);
  if (!origin) throw new FactoryError("invalid", "this call needs the calling session (origin)");
  return { repo: await primaryOf(repo ?? ".", cwd), identity: { role: "supervisor", session: origin } };
}

export async function callingAgent(repo: string | undefined, context: ActionContext): Promise<CallingAgent> {
  const { repo: brainstormRepo, identity } = await identifyCaller(repo, context);
  const author = identity.role === "architect" ? { ...identity, run: requiredValue(AGENT_VALUE.architectRun) } : identity;
  return { repo: brainstormRepo, author };
}
