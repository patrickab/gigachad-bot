# `packages/completion-bridge/src/conformance`

Shared test suite that every chat-completion adapter must pass, so that adapters stay interchangeable.

An adapter connects the package to one way of reaching language models, such as Pi or the OMP command-line tool. Each adapter's own tests call this suite with a stub of its provider. The suite scripts what the stub does next (answer, refuse, break off or hang) and checks both what the adapter returns and what reached the provider.

## Boundaries

- Tests only what holds for every adapter; behaviour of a single adapter belongs in that adapter's own tests
- Reaches loopback at most: no real model, login, `omp` binary or network

## Where to change

- Require a new behaviour of every adapter: `packages/completion-bridge/src/conformance/index.ts`
- Let tests script a new kind of provider behaviour: `packages/completion-bridge/src/conformance/subject.ts`

## Parent

- [`packages/completion-bridge/src/`](../src.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`index.ts`](conformance/index.ts.md)     | Shared test suite that every chat-completion adapter must pass, run against a scripted fake provider. |
| [`subject.ts`](conformance/subject.ts.md) | Defines the fake-provider setup an adapter must supply to run the shared adapter test suite. |

## Entry points

- [`packages/completion-bridge/src/conformance/index.ts`](conformance/index.ts.md) — Package entry `completion-bridge/conformance`: the suite an adapter's tests run

## Imports from

- [`packages/completion-bridge/src/`](../src.md)
