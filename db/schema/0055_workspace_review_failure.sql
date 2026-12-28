-- Why a review failed, so that nothing was judged (contract review-findings): such a round has no verdict and no findings.
-- Null also for one that broke off without a reason. `findings` holds objects from here on, the lines of older rounds stay.
ALTER TABLE workspace_reviews ADD COLUMN failure text;
