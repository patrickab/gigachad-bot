# `src/frontend/features/notebook/notebook-theme.css`

Gives the notebook editor the app's look: maps app colors and fonts onto JupyterLab's and hides unused chrome.

JupyterLab is styled through its own `--jp-*` variables, which this sheet points at the app's role tokens. What the library exposes no variable for (terminal colors in output, the completion popup, layout) is overridden by class.

Consumes:
- The app's role tokens, which switch between dark and light by themselves
- The syntax palette `--nb-syn-*` from `packages/chat-ui/src/scheme.css`, imported app-wide by `app/globals.css`
- The `.gc-nb` wrapper the notebook editor puts around the notebook

Provides:
- Styles for the `gc-syn-self` and `gc-syn-attribute` marks that the syntax highlighter sets

Invariants:
- The variable block keeps the selector `html:root`: a plain `:root` loses to the rule the library's theme injects at the end of the body
- Tokens the Jupyter web components parse (`--jp-layout-color1`, `--jp-brand-color1`, `--jp-error-color1`) are sRGB literals, they reject `oklch()`
- Each literal needs its light value in the `html.light:root` rule, only token references switch by themselves
- `--jp-border-radius` stays in px, the toolkit reads it with `parseInt`

Facts:
- Menus, dialogs and the completer render on the body, outside `.gc-nb`: only the variables or unscoped rules reach them
- The scrollbar thumb color is a raw rgb triplet because the library wraps it in `rgb()`
- CodeMirror's highlight classes are hashed, so the bold reset hits every span of a code line
- 256-color and truecolor terminal output arrives as inline styles, which only the CSS filter can tone down

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)
