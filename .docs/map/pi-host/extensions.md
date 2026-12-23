# `pi-host/extensions`

Pi extensions pi-host ships for the Pi engine's threads: the gateway provider and the user memory prompt block.

They live in pi-host so they resolve pi-host's packages (memory-store among them); role files list them under their Pi harness's extensions. Every role loads the gateway provider; only the roles that remember load the user memory prompt block.

## Parent

- [`pi-host/`](../pi-host.md)

## Contents

| Name                                                       | Description |
| ---------------------------------------------------------- | --- |
| [`gateway-provider.ts`](extensions/gateway-provider.ts.md) | Pi extension that registers provider `gateway`, pi-host's completion gateway, in a role thread's Pi process. |
| [`user-memory.ts`](extensions/user-memory.ts.md)           | Pi extension the remembering roles (`roles/*.role.md` that list the user memory tools) load into their Pi threads:… |
