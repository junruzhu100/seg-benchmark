# SEG Two-Round Review Protocol

Corresponds to the "Quality Control and Dataset Statistics" section of the
paper (Section 2.1.3) and Appendix A.6.

1. **First round (annotation).** Each instance is independently annotated by
   **three** construction-team annotators.
2. **Second round (review).** Each annotated instance is then reviewed by
   **five** review-team members.
3. **Approval rule.** An annotation is approved only when **at least four**
   of the five reviewers concur; otherwise it is returned for re-annotation
   (revision).
4. **Second-pass audit.** Approved instances undergo a **second-pass audit on
   a sampled basis** to ensure final quality; the audit serves as a further
   safeguard against systematic annotation drift.
