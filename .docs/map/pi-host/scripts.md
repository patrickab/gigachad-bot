# `pi-host/scripts`

One-off maintenance scripts for pi-host that the owner runs by hand with bun.

Holds the one-time conversion of the old user memory .json files into user_memory topics. Scripts here are not part of the running service and may be deleted once run.

## Parent

- [`pi-host/`](../pi-host.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`convert-user-memory.ts`](scripts/convert-user-memory.ts.md) | One-time conversion of the old user memories `&lt;root>/user/&lt;stem>.json` into user_memory topics. Run once after landing… |
