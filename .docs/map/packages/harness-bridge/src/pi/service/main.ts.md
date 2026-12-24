# `packages/harness-bridge/src/pi/service/main.ts`

Starts the background service that runs Pi sessions, as a process of its own.
Entry: Pi service process, launched detached by the engine's client

The engine's client launches this process detached, so sessions keep running when the application that started them goes away. It loads the session features, serves until told to stop, then exits.

Consumes:
- One command line argument: the launch settings as JSON
- Extra modules named in those settings, which can add operation groups or service modules

Provides:
- An orderly stop on SIGTERM and SIGINT once it serves; the signals are not handled while it still starts

Facts:
- Exit code 0 also means that another service already serves the state directory, which is no failure

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/service/protocol.ts`](protocol.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
