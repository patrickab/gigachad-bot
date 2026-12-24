# `src`

The app's source: Python backend and its libraries, web frontend, Linux desktop app and the diagram service.

The user works in the web frontend, a set of static files shown by a browser or by the desktop app's native window. Everything dynamic comes from the backend.

A request from the frontend reaches a route in `backend/`, which checks who is asking and leaves most of the work to `lib/`. There the rules are applied and user data is stored in PostgreSQL; model calls and agent threads go on to genai-host, a companion service outside this directory, and architecture diagrams to the small service in `c4/`. A stored change is announced by the database, and the backend passes it on to the user's open tabs. The backend's settings sit at this level because both the backend and its libraries read them.

## Boundaries

- The frontend's data types are generated from the backend's API schema: a schema change has to be regenerated there
- The diagram service stores nothing: the backend owns the diagrams

## Where to change

- Add or change something the user does from screen to storage: `src/backend/routes`, `src/frontend/features`, `src/frontend/lib/client`, `src/lib`
- Add a backend setting read from the environment: `src/config.py`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                            | Description |
| ------------------------------- | --- |
| [`backend/`](src/backend.md)    | The Python web server behind the app: its web API, access checks, live sync and helper processes. |
| [`c4/`](src/c4.md)              | The diagram service: parses, lays out and edits architecture diagrams for the Python backend. |
| [`desktop/`](src/desktop.md)    | The Linux desktop app: a native window around the web frontend, with notifications and self-updates. |
| [`frontend/`](src/frontend.md)  | The app's web frontend: the desktop workspace, the phone UI and shared-link pages, built with Next.js as static files. |
| [`lib/`](src/lib.md)            | The backend's logic behind its routes: storage, model calls, agent threads, factory access, previews and documents. |
| [`config.py`](src/config.py.md) | Backend settings from the environment: storage folders, allowed browser origins, deployment mode and model keys. |

## Imports from

- [`deploy/`](deploy.md)

## Imported by

- [`templates/latex/`](templates/latex.md)
