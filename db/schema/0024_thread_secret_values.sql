-- A secret request may be answered with a literal value: pi-host holds that value in memory, the row records only that it
-- was answered by value. An answered row has exactly one of a reference or the by-value mark.
ALTER TABLE thread_secret_requests ADD COLUMN answered_by_value boolean NOT NULL DEFAULT false;
ALTER TABLE thread_secret_requests DROP CONSTRAINT thread_secret_requests_check;
ALTER TABLE thread_secret_requests ADD CONSTRAINT thread_secret_requests_answer_check
    CHECK ((state = 'answered') = ((reference IS NOT NULL) <> answered_by_value));
