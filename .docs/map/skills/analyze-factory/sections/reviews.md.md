# `skills/analyze-factory/sections/reviews.md`

Part of the factory analysis skill on judging whether reviews find what matters and their translations are right.

Reviews are judged by what became of their findings. Translations, short plain-language versions of workspace reviews for the user, have no recorded verdict, so a weekly sample of them is judged by hand with a stronger model.

Consumes:
- `findings` and `allReviews` of `frames.py`, review texts and translations of `perf.review_records`
- A full `perf.factory_export --all`, and reviewed git trees under `refs/factory/reviewed/`

Provides:
- The meaning of each finding outcome and queries per severity and model
- The procedure to draw, judge and count a translation sample, with six fixed questions
- What a record holds to run a review or translation again, and what is missing

Invariants:
- The sample order, the judge and the question texts stay fixed within a series; a change starts a new one

Facts:
- A null outcome means unanswered or unrecorded, not left open: never count it into a share
- Count findings with `findings`, not `reviews.findings`, which includes findings copied into approvals without a reviewer run
- The sample holds private code: it goes only to a provider that already gets it and is deleted afterwards
- No command runs a review or translation again, and nothing in the repository judges translations

## Directory

- [`skills/analyze-factory/sections/`](../sections.md)
