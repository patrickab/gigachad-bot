import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lib.host_programs.pty_process import PtyProcess

EXECUTOR_WORKERS = 2
TERMINALS = 3 * EXECUTOR_WORKERS


async def test_terminals_waited_for_leave_the_default_executor_free(tmp_path: Path) -> None:
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(EXECUTOR_WORKERS))
    terminals = [
        PtyProcess.spawn(["/bin/sh", "-c", f"read line; exit {number}"], cwd=tmp_path, rows=24, cols=80)
        for number in range(TERMINALS)
    ]
    try:
        waits = [asyncio.create_task(terminal.wait()) for terminal in terminals]
        await asyncio.sleep(0)

        assert await asyncio.wait_for(asyncio.to_thread(lambda: "saved"), 1) == "saved"
        assert not any(wait.done() for wait in waits)

        for terminal in terminals:
            terminal.write_input(b"\n")
        assert await asyncio.wait_for(asyncio.gather(*waits), 10) == list(range(TERMINALS))
    finally:
        for terminal in terminals:
            await terminal.close()
