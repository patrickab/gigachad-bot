from pathlib import Path
import subprocess

from tests.shell import REPOSITORY, environment_with, fake_command, run_script

SCRIPT = REPOSITORY / "scripts/backup-production-database.sh"
OLDER_BACKUPS = [f"prod-gigachad-2026120{day}-040000.dump" for day in (1, 2, 3)]


def back_up(home: Path, docker: str) -> subprocess.CompletedProcess[str]:
    """Run the script beside three older backups, with `docker` as the body of the docker command."""
    backups = home / "backups/gigachad"
    backups.mkdir(parents=True)
    for name in [*OLDER_BACKUPS, "notes.txt"]:
        (backups / name).write_text("older\n")
    binaries = home / "bin"
    binaries.mkdir()
    fake_command(binaries, "docker", docker)
    return run_script(SCRIPT, environment_with(binaries, HOME=str(home)))


def test_a_fourth_backup_replaces_the_oldest(tmp_path: Path):
    done = back_up(tmp_path, 'if [[ $* == *pg_dump* ]]; then echo new; else [[ "$(cat)" == new ]]; fi\n')

    assert done.returncode == 0, done.stderr
    backups = sorted((tmp_path / "backups/gigachad").glob("*.dump*"))
    assert [backup.name for backup in backups[:2]] == OLDER_BACKUPS[1:]
    assert [backup.read_text() for backup in backups[2:]] == ["new\n"]
    assert backups[-1].stat().st_mode & 0o077 == 0
    assert (tmp_path / "backups/gigachad/notes.txt").exists()


def test_a_backup_that_cannot_be_read_back_deletes_no_other(tmp_path: Path):
    done = back_up(tmp_path, "if [[ $* == *pg_dump* ]]; then echo damaged; else exit 1; fi\n")

    assert done.returncode != 0
    assert sorted(path.name for path in (tmp_path / "backups/gigachad").glob("*.dump*")) == OLDER_BACKUPS
