# `.vscode/launch.json`

Debugger launch settings for Visual Studio Code: run the open test file, or a Streamlit app.

Consumes:
- The Python debugger extension of the editor and a workspace `.env` file for the Streamlit entry

Provides:
- A pytest run of the open file with the repository root and `src` as import roots

Facts:
- The Streamlit entry starts `src/main.py`, which the repository does not hold

## Directory

- [`.vscode/`](../.vscode.md)
