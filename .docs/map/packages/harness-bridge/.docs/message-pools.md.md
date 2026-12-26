# `packages/harness-bridge/.docs/message-pools.md`

Explains message pools: how agents that work together message each other, what is guaranteed, what a host provides.

For whoever changes the pools or gives the agents of a program one. A pool is a group of agents that may message each other: harness-bridge stores and delivers the messages, and the program that opened the pool, its owner, says who is in it. The document shows the flow in a diagram and uses genai-host's intercom, which connects all agent sessions, as the example.

Consumes:
- The behaviour of src/messagePools, which it describes by hand
- The membership rules of genai-host's intercom: a change there makes the example wrong
- The terminal client protocol in the package's README, by which sessions the engine does not run read and confirm messages

Provides:
- What the owner of message pools has to provide, how it serves a post (fetch, store, confirm), and the traps of its reaction to stored messages
- What message pools guarantee across crashes, and that a power loss can lose a message already recorded as delivered from Pi's conversation

Facts:
- A reaction to a stored message that hangs holds back every later send, ask and reply of all pools
- An owner that answers empty or `ended` when it cannot tell sends undelivered messages back to their senders: it has to reject instead

## Directory

- [`packages/harness-bridge/.docs/`](../.docs.md)
