// Consumer type-check fixture, checked by `bun run types` only (never run).
// Imports from the package entries alone, the way genai-host does, and proves that they are enough to run message
// pools: an owner, the pools joined to a tool server, a post served, and an exhaustive switch over the message kinds.
// Also pools without a tool server, into which the program writes itself and whose tool it calls directly.
import type { Engine, SessionId } from "harness-bridge";
import {
  openMessagePools,
  poolToolListing,
  type Address,
  type MessageId,
  type MessagePools,
  type NewPoolMessage,
  type Pool,
  type PoolMember,
  type PoolMessage,
  type PoolOwner,
  type PostAddress,
  type Seat,
  type Standing,
} from "harness-bridge/message-pools";
import { createToolServer, type RunningToolServer, type Tool, type ToolContext } from "harness-bridge/tools";

const CREW: Pool = { name: "crew", purpose: "Builds the thing" };
const LEAD: PostAddress = "post:lead";

function assertNever(value: never): never {
  throw new Error(`unhandled variant ${JSON.stringify(value)}`);
}

class CrewOwner implements PoolOwner {
  private readonly pausedBy = new Set<MessageId>();
  private readonly answered = new Set<MessageId>();

  constructor(
    private readonly leadSession: SessionId,
    private readonly builders: ReadonlySet<SessionId>,
  ) {}

  async seatsOf(session: SessionId): Promise<Seat[]> {
    if (session === this.leadSession) return [{ pool: CREW, address: LEAD }];
    return this.builders.has(session) ? [{ pool: CREW, address: session }] : [];
  }

  async members(_pool: string, viewer: Address): Promise<PoolMember[]> {
    const lead: PoolMember = { address: LEAD, name: "Lead", role: "decides", isAboveViewer: viewer !== LEAD };
    const builders = [...this.builders].map(
      (address): PoolMember => ({ address, name: null, role: "builds", detail: "idle", isAboveViewer: false, isListedOnQueryOnly: true }),
    );
    return [lead, ...builders];
  }

  async standing(_pool: string, address: Address): Promise<Standing> {
    const isMember = address === LEAD || this.builders.has(address as SessionId);
    return isMember ? { state: "member" } : { state: "ended", inCharge: LEAD };
  }

  async onStored(message: PoolMessage): Promise<void> {
    switch (message.kind) {
      case "question":
        if (message.default === null && !this.answered.has(message.id)) this.pausedBy.add(message.id);
        return;
      case "answer":
        this.answered.add(message.question);
        this.pausedBy.delete(message.question);
        return;
      case "returned":
        this.pausedBy.delete(message.original);
        return;
      case "message":
        return;
      default:
        assertNever(message);
    }
  }
}

export async function servePools(
  engine: Engine,
  owner: CrewOwner,
): Promise<{ pools: MessagePools; server: RunningToolServer }> {
  const pools = await openMessagePools({ owner, engine, statePath: "/var/lib/consumer/messages.sqlite" });
  const tools = [pools.tool({ name: "crew_messages" })];
  const server = await createToolServer({ name: "crew-tools", engine, tools, messagePools: pools });
  return { pools, server };
}

/** `store` keeps the ids together with what the messages change, in one step. */
export async function serveLead(pools: MessagePools, store: (messages: PoolMessage[]) => Promise<void>): Promise<void> {
  const messages = await pools.pending(LEAD);
  await store(messages);
  await pools.confirm(LEAD, messages.map((message) => message.id));
}

/** Pools handed to no tool server: the program offers `tool` itself, under the listing. */
export async function openPostsOnly(engine: Engine, owner: CrewOwner): Promise<{ pools: MessagePools; tool: Tool }> {
  const pools = await openMessagePools({ owner, engine, statePath: "/var/lib/consumer/posts.sqlite" });
  return { pools, tool: pools.tool({ name: poolToolListing("crew_messages").name }) };
}

export async function callDirectly(tool: Tool, context: ToolContext): Promise<string> {
  return (await tool.call({ action: "list" }, context)).text;
}

/** Answers all that waits for the lead; `answerIds` are the program's own, so a repeat stores nothing twice. */
export async function answerForLead(pools: MessagePools, answerIds: ReadonlyMap<MessageId, MessageId>): Promise<void> {
  for (const question of await pools.openQuestions(LEAD)) {
    const answer: NewPoolMessage = {
      kind: "answer",
      id: answerIds.get(question.id),
      question: question.id,
      pool: question.pool,
      from: LEAD,
      to: question.from,
      text: question.default ?? "decide yourself",
    };
    const stored: PoolMessage = await pools.post(answer);
    await pools.post({ kind: "message", pool: CREW.name, from: LEAD, to: question.from, text: `see ${stored.id}` });
  }
}

export async function printPending(pools: MessagePools): Promise<void> {
  const posts: PostAddress[] = await pools.pendingPosts();
  for (const post of posts) {
    for (const message of await pools.pending(post)) {
      const { text, summary } = await pools.textOf(message);
      console.log(summary, text);
    }
  }
}

export async function endBuilder(pools: MessagePools, builder: SessionId): Promise<void> {
  pools.standingChanged(builder);
  await pools.close();
}
