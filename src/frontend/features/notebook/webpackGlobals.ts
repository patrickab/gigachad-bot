/**
 * Declares webpack's `__webpack_public_path__`, which `@datalayer/jupyter-react` assigns and Turbopack does not declare.
 * Import it before the library, which throws otherwise.
 */
const scope = globalThis as { __webpack_public_path__?: string }
scope.__webpack_public_path__ ??= `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/_next/`

export {}
