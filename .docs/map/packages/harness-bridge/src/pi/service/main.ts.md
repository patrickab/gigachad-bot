# `packages/harness-bridge/src/pi/service/main.ts`

Starts the background service that runs Pi sessions, as a process of its own.
Entry: Pi service process, launched by the engine's client

The engine's client launches this process detached, so sessions keep running when the application that started them goes away, or in the application's process group when the service is to end with it. It loads the session features, serves until told to stop, then exits.

Consumes:
- One command line argument: the launch settings as JSON
- Extra modules named in those settings, which can add operation groups or service modules
- The variable naming the performance recording instance; without it nothing is recorded

Provides:
- An orderly stop on SIGTERM and SIGINT once it serves; the signals are not handled while it still starts

Invariants:
- The sources are fingerprinted before they are loaded, so a change in between makes the service look outdated, never current; static imports of the session code would break that order
- Performance recording starts before anything here can start a process and before the event loop is watched, which does nothing while recording is off

Facts:
- Exit code 0 also means that another service still owns the state directory; the client relies on it to start one again when that service was only shutting down
- A Bun child started without `env` would still get the recording variable the start removed, so every child of the service has to be given its environment

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/extraModules.ts`](../extraModules.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/wire/protocol.ts`](../wire/protocol.ts.md)
- [`packages/harness-bridge/src/pi/wire/serviceLaunch.ts`](../wire/serviceLaunch.ts.md)
- [`packages/harness-bridge/src/pi/wire/sourceFingerprint.ts`](../wire/sourceFingerprint.ts.md)
