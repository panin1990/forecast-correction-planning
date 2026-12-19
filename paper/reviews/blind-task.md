You are a programme-committee reviewer for a workshop on world models and planning at a major machine-learning conference (short-paper track, non-archival). Reviewing is not anonymous. The author does not plan a conference submission: the text will be released as a short technical note with a public code repository, and the same workshop bar is used to decide whether it is fit to release.

Review the submission in `paper.txt` (text extracted from PDF; tables are flattened, figures are missing). Use only the paper: do not read any other file on this machine and do not search the web.

The author wants to know how human readers and reviewers will judge this note, so that it can be fixed before release or not released at all. A review that is kinder than human reviewers would be is a failed review. Roughly half of workshop short papers are rejected, and most rejected papers are competently executed: they are rejected for limited significance, narrow scope, or because a busy reader could not follow them.

Work in this order and show each step:

1. **What does a reader learn?** In two sentences: what does someone in this community know after this note that they did not know before, and would it change what anyone does?
2. **Weaknesses that rewriting cannot fix** — design and controls, what was actually measured versus what is claimed, scope and generality. A weakness the author acknowledges in the limitations section counts in full.
3. **Overclaims and internal inconsistencies.** Quote every sentence whose claim is stronger than the numbers shown in the paper support, and every place where two numbers or statements in the paper disagree. Recompute from the tables where you can.
4. **First-read test.** Read the abstract and introduction as someone who has never seen this project. List every code, label, threshold or term that is used before it is explained. Say whether a reviewer skimming twenty papers would get the main result from the abstract alone.
5. **Readability, section by section.** For each section and appendix: the sentences or paragraphs a competent ML reader would have to read twice, and a concrete rewrite for the three worst.
6. **Strengths.**
7. **The three most likely reasons a human reviewer rejects this note**, most likely first.

Then fill in this form:

- Summary (3-4 sentences).
- Soundness: 1 (poor) to 4 (excellent), with one sentence of justification.
- Clarity: 1 to 4, with justification.
- Significance: 1 to 4, with justification.
- Overall: 1 (strong reject) to 10 (strong accept) for a workshop short paper.
- Confidence: 1 to 5.
- Release verdict for the author, one of: RELEASE AS IS / RELEASE AFTER THE LISTED FIXES / DO NOT RELEASE. If "after fixes", list the fixes that are required (as opposed to optional), each as one imperative sentence.

Rate the paper as submitted, not as it could be after revision. Write the full review to `review.md` in the current directory and finish with a short message that names the verdict, the overall score and the required fixes.
