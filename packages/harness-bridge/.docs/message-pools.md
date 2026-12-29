# Message pools

How agents that work together message each other. Read it before you change `src/messagePools/`, or to give the agents of a program a pool.

## Big picture

A **pool** is a group of agents that may message each other. harness-bridge stores and delivers the messages; the program that opens the pools, their **owner**, only says who is in them.

```mermaid
flowchart TB
  A[Agent] -- "send, ask, reply" --> T[Pool tool]
  T -- who is in the pool? --> O[Owner]
  T -- stores --> I[("Inboxes<br/>one per address")]
  I -- oldest first --> D[Delivery]
  D -- is it still a member? --> O
  D -- wakes with the message --> S[Session]
  D -- recipient is gone --> R[Back to the sender]
  I -- fetched by the owner --> P[Post]
```

- **Pool**: a name and a purpose, one sentence that tells agents what it is for. An agent can be in several
- **Member**: an address with a role, i.e. when and why to contact it, and optionally a name and one line of present facts
- **Address**, one of two:
  - a session's own id
  - a **post**, `post:<name>`: whoever is in charge of something, while the session behind it changes
- **Members are computed, never stored**: the owner is asked at each use. So nobody has to join or leave, and the list cannot disagree with the program's own state

## What agents can do

One tool with five actions. None of them waits: an answer arrives later as a message.

| Action | Does |
|---|---|
| `list` | shows the agent's pools and their members; `query` also finds members a plain list leaves out |
| `send` | leaves a message for a member |
| `ask` | asks a question, with a `default`: what the asker does until the answer comes |
| `reply` | answers a question the agent received |
| `read` | shows a message to the agent again, whole |

- **A question must not hold anybody up**, hence the default. It may be left out only towards a member that is above the asker, and only then may the owner pause the asker's work
- **The sender is the calling session**: no input names it
- **A member that ended** is refused as recipient, naming who is in charge now, if anybody

## Delivery

- A message is stored before the tool or `pools.post` answers, at the end of its recipient's one **inbox**
- **To a session it is pushed**: an idle one starts a turn with it, a running one gets it between its steps, which can take as long as a tool call
  - A session with a bound grant is reached through `engine.injectContext` with a `key`. A failed attempt (engine down, session open in a terminal Pi) is repeated every 30 s
  - Any other session, e.g. a terminal Pi, reads its event stream and confirms: [README, "Terminal client"](../README.md#terminal-client-a-pi-not-started-by-harness-bridge)
  - A member whose standing says `isReachedInTurnOnly` gets no turn started: what its running turn did not read goes back to the sender. It then also stands in that session's conversation, for a turn somebody else starts
- **To a post it is never pushed**: the owner [fetches it](#serving-a-post) for whoever holds the post
- Before each attempt the owner is asked whether the recipient is still a member. What an ended or unknown address did not receive goes back to its sender as `returned`, once. A `returned` message whose own recipient is gone too is dropped and logged
- A message that goes back more than a day after it was stored starts no turn in its sender: it reads it with its next one. Whoever serves a post asks `isLateReturn` for it

## Guarantees

- A message whose id the tool or `pools.post` answered survives a crash, a restart and a power loss: it lies in the store
- One inbox per address across all pools, delivered in the order stored; an address that cannot be reached holds back no other one
- A crash of any process neither loses a message nor gives it twice. For outside sessions this needs a client that keeps its obligations
- Not covered: a power loss right after a delivery. Pi does not force its session file to disk, so a message recorded as delivered can then be missing from the conversation
- Not covered: the pools closing or crashing while a message is being steered into a running turn. The session can still read it while the store has it as undelivered; if its address has ended by the next opening, the sender gets it back as `returned` although it arrived
- Undelivered messages are kept without limit. Delivered ones, open questions included, stay readable and answerable for 30 days and are then deleted

## Using pools in a program

A host needs a connected engine, a file for the messages, a `PoolOwner`, and a [tool server](../README.md#tool-server-kit-harness-bridgetools) to reach sessions by their own id.

```ts
import { openMessagePools } from "harness-bridge/message-pools";

const pools = await openMessagePools({ owner, engine, statePath: "/var/lib/consumer/messages.sqlite", toolName: "crew_messages" });
const server = await createToolServer({
  name: "factory",
  engine, // the same one
  tools: [...tools, pools.tool],
  statePath: "/var/lib/consumer/tool-tokens.json", // without it a restart no longer knows the engine's sessions
  messagePools: pools,
});
```

- The types and what each promises: [`src/messagePools/types.ts`](../src/messagePools/types.ts). A complete small owner: [`test/messagePools/poolConsumer.ts`](../test/messagePools/poolConsumer.ts)
- The tool is an ordinary tool: a session has it once its grant names it. `toolName` is its name, which the texts agents read mention
- Delivery to sessions starts with the server, with what an earlier run left undelivered. Pools belong to one server at most
- Without a server everything works except reaching sessions addressed by their own id: enough when every address is a post
- `pools.tool` may be served by several servers of the process at once and called directly. `poolToolListing(name)` is its name, description and input schema alone, for a program that offers the tool without a server
- One open `MessagePools` per `statePath`, across processes: a second one rejects until the first closed or its process died
- Close pools and server in either order. `close` waits for no engine or owner call under way: what such a call did is not recorded, and it is repeated at the next opening

### What an owner provides (`PoolOwner`)

- `seatsOf`, `members` and `standing` are asked at each use, so the owner keeps the only record of who is where. They have to agree with each other
- They reject when the truth cannot be found out. A rejection is repeated; an empty answer or `ended` is believed, and `ended` or `unknown` sends undelivered messages back to their senders
- One tool call asks `members` once for every seat of the caller, so an owner answers it from small reads
- `standingChanged` makes the pools look at an address at once instead of at the next repeat; nothing depends on it
- `isAboveViewer` decides who may be asked without a default. Only such a question may pause its asker

**Reacting to messages (`onStored`)**, e.g. to pause work until a question is answered
- The sender's tool call waits for the first call, so a pause stands before the asker goes on
- First calls run one after another, in the order stored. One that hangs holds back every later `send`, `ask` and `reply` of all pools: keep it short
- One that rejects is called again within 30 s, also after a restart, and may come twice: make it idempotent by `message.id`
- When it failed for a question, the answer can come first and the question afterwards. Remember answered questions and start no pause for one of them. A question that comes back as `returned` gets no answer: end its pause then too
- What an earlier run left without a reaction is called as soon as the store is open, possibly before `openMessagePools` has returned. An owner that needs the pools in `onStored` rejects until it has them
- It may call `pools.pending`, but neither a tool of the pool nor `pools.post`: it would wait for itself

### Serving a post

The owner fetches the messages of a post when it starts a turn for whoever holds the post now:

1. `pools.pending(post)`: the undelivered messages, oldest first
2. Store their ids together with the state they change, in one step
3. `pools.confirm(post, ids)`

- After a crash between 2 and 3 `pending` answers them again; the stored ids tell that they were handled
- An open question to a post stays open for its successor: whoever holds the post may answer it, also once it was confirmed
- `pools.pendingPosts()` names every post that has undelivered messages
- `pools.textOf(message)` is what an agent should read of a message, how to reply included

### Writing from the program itself

- `pools.post(message)` stores a `message`, `question` or `answer` with the guarantees of the tool, and resolves after the first `onStored` call
- Give it an `id` (a UUID) to repeat it safely: an id the store holds stores nothing and answers the stored message, also for an `answer` that closed its question itself, and also when the original went back
- An `answer` to a question that is not open rejects with `conflict`. That `from` and `to` fit the question is up to the program
- Membership is not checked. What the recipient can no longer get arrives at `from` as `returned`; it is dropped and logged when `from` is no member of the pool either
- `pools.openQuestions(address)`: questions to it that have no answer and did not go back, delivered or not
- `unavailable` (closed pools, a store that cannot be written) says in its text whether the message is stored

## Example: the intercom

genai-host's tool `intercom` lets every agent session message every other one. It is one pool, `sessions`. [`genai-host/src/tools/intercom.ts`](../../../genai-host/src/tools/intercom.ts) is its owner:

| Question to the owner | Its answer |
|---|---|
| Who is a member? | every session of the engine that is neither archived nor hidden, and terminal sessions the engine does not know that called the tool within the last 30 days |
| Who is listed without a query? | the caller, and who runs or was active within the last 24 hours: the engine knows thousands of sessions |
| Who is above whom? | nobody, so every question needs a default |
| Who still gets messages? | also an archived session. A hidden one, e.g. a factory agent, does not: it has no tool of this pool, and its own program's pools reach it. Otherwise only one the engine does not find, and that did not call lately, counts as gone; an engine that fails to answer never does |

- It has no posts and does not react to messages (`onStored`)
- When a session is deleted, genai-host calls `standingChanged`, so what it never received goes back at once
- State files and what happens when they cannot be opened: [architecture, "Tool server"](../../../.docs/architecture.md#tool-server)
