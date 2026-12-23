"""The repository index's store without the database."""

from lib.repository_index import Repository


class MemoryRepositoryStore:
    """`repository_index.RepositoryStore` in a list."""

    def __init__(self) -> None:
        self.repositories: list[Repository] = []

    def load(self) -> list[Repository]:
        return list(self.repositories)

    def replace(self, repositories: list[Repository]) -> tuple[int, int]:
        old, new = {r.name for r in self.repositories}, {r.name for r in repositories}
        self.repositories = list(repositories)
        return len(new - old), len(old - new)

    def add(self, repository: Repository) -> None:
        self.repositories = [r for r in self.repositories if r.name != repository.name] + [repository]
