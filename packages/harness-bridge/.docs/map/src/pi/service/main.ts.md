# `src/pi/service/main.ts`

Entry of the detached Pi service process, started by client.ts with the ServiceLaunch as JSON argv.
Entry: bun src/pi/service/main.ts '<ServiceLaunch JSON>'

Loads extra modules, registers the session methods and runs the service; exits 0 when another service already serves the state dir or after a stop (SIGTERM/SIGINT stop it in order).

Consumes:
- ServiceLaunch JSON in argv[2]
- runService (server.ts)
- sessionMethods (sessionMethods.ts)

Provides:
- The service process

Invariants:
- No process-level uncaughtException/unhandledRejection handler is installed (grep of src/pi finds none): under Bun an unhandled rejection ends the service with exit 1

## Directory

- [`src/pi/service/`](../service.md)

## Imports

- [`src/pi/service/protocol.ts`](protocol.ts.md)
- [`src/pi/service/server.ts`](server.ts.md)
- [`src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
