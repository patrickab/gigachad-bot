# `src`

The app's source: Python backend and its libraries, web frontend, Linux desktop app and the diagram service.

The backend's settings, read from the environment, sit at this level because both the backend and its libraries use them.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                            | Description |
| ------------------------------- | --- |
| [`backend/`](src/backend.md)    | The FastAPI backend: app assembly, identity and access gates, background services and one router file per route family. |
| [`c4/`](src/c4.md)              | ? |
| [`desktop/`](src/desktop.md)    | ? |
| [`frontend/`](src/frontend.md)  | ? |
| [`lib/`](src/lib.md)            | The backend's libraries: storage, model calls, agent threads, factory access, previews, files and documents. |
| [`config.py`](src/config.py.md) | Backend settings from the environment: storage folders, allowed browser origins, deployment mode and model keys. |

## Imported by

- [`templates/latex/`](templates/latex.md)
