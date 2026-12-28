-- What became of a review's findings, by their ids (contract finding-answers). `findings` holds all that are open after the
-- review, the carried-over ones included, and `fix` the agent's answers to them; an older `fix` answers by position.
ALTER TABLE workspace_reviews
    -- What the reviewer said of the findings of the rounds before; null in older rows.
    ADD COLUMN earlier jsonb,
    -- The user's decisions on this round's findings; null without one.
    ADD COLUMN rulings jsonb;
