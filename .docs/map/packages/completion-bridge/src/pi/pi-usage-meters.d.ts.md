# `packages/completion-bridge/src/pi/pi-usage-meters.d.ts`

Hand-written types for the two quota helpers taken from the plain-JavaScript package pi-usage-meters.

Consumes:
- The behaviour of `pi-usage-meters/extensions/core.js`, which ships no types of its own

Provides:
- Types for reading a provider's OAuth token and for fetching JSON with a bearer token

Facts:
- Nothing checks these types against the package: they need a look when its pinned version changes
- The quota file pulls them in with a reference comment, so that consumers compiling the package's sources find them too

## Directory

- [`packages/completion-bridge/src/pi/`](../pi.md)
