# Release checklist (run before any publish)

This bundle is prepared locally. **Nothing is pushed** until the project owner reviews and
approves. When/if publishing:

- [ ] Safety scan clean — no third-party assistant / tooling names, no credentials
      of any kind, and no absolute local paths (`/Users/...`) in any
      public-facing file. (Run a project-internal grep over the agreed forbidden-term list.)
- [ ] No private data used (synthetic + local hashing embedder only).
- [ ] No unrelated third-party material included.
- [ ] Results are honest: positive **and** negative findings reported; metrics defined
      (`recall@1` = identification; `mean_cosine` = fidelity); baselines are non-strawman.
- [ ] No overclaims ("state of the art", "first ever", "new physics", "patent pending").
- [ ] Figures present in `figures/` and match the reported numbers; honest axes.
- [ ] Reproduction commands work from a clean checkout; `requirements.txt` minimal.
- [ ] `METHOD_OVERVIEW.md`, `RESULTS_PREVIEW.md`, `IP_NOTICE.md` consistent with the repo's
      `docs/results_report.md` and `docs/limitations.md`.

## Contents of this bundle
- `README.md`, `METHOD_OVERVIEW.md`, `RESULTS_PREVIEW.md`, `IP_NOTICE.md`, this checklist.
- `figures/` — polished, honest figures.
- (Code is not IP-sensitive; the full prototype ships in the project repo's `src/crisp/`.)
