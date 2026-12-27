"""Measures the search over all sessions of the user, for words that many, few and no sessions hold.

- Read-only. The variants differ in how many session files the search must read and parse
- The first run of a word is the slow one: the engine keeps the texts of the files it parsed last
"""

from secrets import token_hex

from perf.bench.common import Read, Results, backend_parser, measured_backend


def main() -> None:
    parser = backend_parser(__doc__, runs=10)
    arguments = parser.parse_args()
    backend = measured_backend(parser, arguments)
    session_count = len(backend.request("GET", "/api/threads").json())

    results = Results("search")
    for _ in range(arguments.runs):
        # Random: a fixed text would be found in the sessions that read this file
        queries = {"common_word": "worktree", "rare_word": "debounce", "no_match": token_hex(12)}
        for variant, query in queries.items():
            answer = backend.read_together([Read("/api/threads/search", {"q": query})])
            match_count = len(answer.responses[0].json())
            detail = {"matches": match_count, "sessions": session_count}
            results.add(variant, ms=answer.ms, bytes=answer.bytes, detail=detail)
    results.print_table(f"a word searched in {session_count} sessions")


if __name__ == "__main__":
    main()
