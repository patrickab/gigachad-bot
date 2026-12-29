# `src/lib/foundation/machine_settings.py`

Lets Python code read this machine's settings and ask whether CPU or memory is scarce.

Consumes:
- `scripts/machine-settings.sh` (`--json` and `scarce`), which needs `bun` on PATH; `packages/machine-settings` owns the meaning of each entry

Provides:
- The effective value of every setting, and the scarcity answer
- `MachineFileError` for a refused machine file (exit code 2), `MachineSettingsUnavailable` when the reader fails otherwise

Invariants:
- The dataclass fields must match the reader's entries in snake_case exactly, else building the settings raises `TypeError`

Facts:
- Every call starts a subprocess and waits for it, without a timeout or cache

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`perf/compact.py`](../../../perf/compact.py.md)
- [`src/backend/websocket_origin.py`](../../backend/websocket_origin.py.md)
- [`src/lib/previews/app_slots.py`](../previews/app_slots.py.md)
- [`src/lib/previews/preview_runtime.py`](../previews/preview_runtime.py.md)
- [`src/lib/previews/workspace_preview.py`](../previews/workspace_preview.py.md)
- [`src/lib/threads/spare_threads.py`](../threads/spare_threads.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`machine_settings`](#interface-machine_settings) | function | ×6 | ×6 | Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`. | `src/lib/foundation/machine_settings.py:40-43` |
| [`MachineFileError`](#interface-MachineFileError) | class | ×4 | ×4 | The machine file is refused, the message names the file and the entry at fault, if there is one. | `src/lib/foundation/machine_settings.py:13-14` |
| [`MachineSettingsUnavailable`](#interface-MachineSettingsUnavailable) | class | ×4 | ×4 | The settings could not be read, e.g. without `bun` on PATH. Nothing is known about the machine file. | `src/lib/foundation/machine_settings.py:17-18` |
| [`MachineSettings`](#interface-MachineSettings) | class | ×1 | ×2 | The effective value of every entry. `packages/machine-settings/README.md` says what each means. | `src/lib/foundation/machine_settings.py:22-37` |
| [`is_machine_scarce`](#interface-is_machine_scarce) | function | ×1 | ×1 | Whether CPU or memory is scarce now; raises as `machine_settings` does. | `src/lib/foundation/machine_settings.py:46-48` |
| [`READER`](#interface-READER) | constant | ×0 | ×0 |  | `src/lib/foundation/machine_settings.py:9` |
| [`REFUSED_EXIT_CODE`](#interface-REFUSED_EXIT_CODE) | constant | ×0 | ×0 |  | `src/lib/foundation/machine_settings.py:10` |

<a id="interface-machine_settings"></a>

**`machine_settings`** · `src/lib/foundation/machine_settings.py:40-43` · function · ×6 files · ×6 uses

```python
def machine_settings() -> MachineSettings
```

Read the settings anew, waiting for a subprocess. Raises `MachineFileError` or `MachineSettingsUnavailable`.

<a id="interface-MachineFileError"></a>

**`MachineFileError`** · `src/lib/foundation/machine_settings.py:13-14` · class · ×4 files · ×4 uses

```python
class MachineFileError(ValueError)
```

The machine file is refused, the message names the file and the entry at fault, if there is one.

<a id="interface-MachineSettingsUnavailable"></a>

**`MachineSettingsUnavailable`** · `src/lib/foundation/machine_settings.py:17-18` · class · ×4 files · ×4 uses

```python
class MachineSettingsUnavailable(RuntimeError)
```

The settings could not be read, e.g. without `bun` on PATH. Nothing is known about the machine file.

<a id="interface-MachineSettings"></a>

**`MachineSettings`** · `src/lib/foundation/machine_settings.py:22-37` · class · ×1 files · ×2 uses

```python
class MachineSettings
```

The effective value of every entry. `packages/machine-settings/README.md` says what each means.

<a id="interface-is_machine_scarce"></a>

**`is_machine_scarce`** · `src/lib/foundation/machine_settings.py:46-48` · function · ×1 files · ×1 uses

```python
def is_machine_scarce() -> bool
```

Whether CPU or memory is scarce now; raises as `machine_settings` does.

<a id="interface-READER"></a>

**`READER`** · `src/lib/foundation/machine_settings.py:9` · constant · ×0 files · ×0 uses

```python
READER
```

<a id="interface-REFUSED_EXIT_CODE"></a>

**`REFUSED_EXIT_CODE`** · `src/lib/foundation/machine_settings.py:10` · constant · ×0 files · ×0 uses

```python
REFUSED_EXIT_CODE
```
