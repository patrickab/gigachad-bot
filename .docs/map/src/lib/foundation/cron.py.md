# `src/lib/foundation/cron.py`

Five-field cron expressions (minute, hour, day of month, month, day of week) as slots on the clocks of a timezone.

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/lib/threads/scheduled_tasks.py`](../threads/scheduled_tasks.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Cron`](#interface-Cron) | class | ×1 | ×1 |  | `src/lib/foundation/cron.py:29-68` |
| [`CronInvalid`](#interface-CronInvalid) | class | ×1 | ×1 | The text is no cron expression; the message says why. | `src/lib/foundation/cron.py:24-25` |

<a id="interface-Cron"></a>

**`Cron`** · `src/lib/foundation/cron.py:29-68` · class · ×1 files · ×1 uses

```python
class Cron
```

<a id="interface-CronInvalid"></a>

**`CronInvalid`** · `src/lib/foundation/cron.py:24-25` · class · ×1 files · ×1 uses

```python
class CronInvalid(ValueError)
```

The text is no cron expression; the message says why.
