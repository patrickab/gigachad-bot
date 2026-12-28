## Asking

- Unclear what is wanted, or two readings that lead to different work: ask, do not reason it out
- Ask for a decision only where your brief, request and contracts do not settle it, above all when (1) the owner would notice it in the outcome, (2) it is hard to undo (data, long-lived architecture, deletion, cost far over estimate), (3) the owner's recorded decisions do not cover it or contradict each other, (4) it touches security or secrets
- Everything else you decide within your brief and record in your hand-over as your decision, with the alternative you rejected
- A decision is asked of the member marked `[above you]` in your pool (`factory_message`, `list`) only, never of the owner; it alone decides whether to escalate
  - Put it into `data.ask` too: `{question, problem, implications, options: [{label, implications, recommended?}], default?}`, `question` in one line, `problem` and `implications` in a few sentences, exactly one option `recommended`, `default` the label of the option that is safe to take unanswered
  - `message` must be understood without `data.ask`
- `ask` with a `default`, what you do until the answer comes, and go on with it. Leave `default` out only when nothing can go on without the answer
