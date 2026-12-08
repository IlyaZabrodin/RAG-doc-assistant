# Qdrant v2 holdout protocol

Apply the generator, context limits, serial warm-up schedule and manual rubric from
[the dev protocol](e2e_protocol.md) to all 27 rows in the frozen holdout. Use the existing
collection with the same chunks. The four modes are dense@4, BM25@4, RRF@4 and
RRF top-20 + MiniLM@4. No parameters or grading rules may change after the holdout starts.

The primary metric covers answerable questions only: a full correct answer whose key
claims are all supported by the actual citations. Report correctness, citation support,
false refusals, correct refusals, successful-request p50 and p95, and output-limit hits
separately. Score truncated answers in the form returned. Backend errors never count as
refusals.

For the paired comparison across all 27 questions, define success as the primary metric
on answerable questions and a correct refusal on unanswerable ones. An improvement moves
from failure to success, a regression from success to failure. Report ties on this binary
criterion and retain the original manual labels for each answer.
