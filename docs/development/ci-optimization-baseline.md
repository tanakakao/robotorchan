# CI optimization — Phase 1 baseline audit

Baseline inspected: `bbe54712b0edc80e8913d6b24ab8131fd9e21c57` (main), 2026-12-16 JST. This document records observations and proposed next steps; no test or workflow behavior is changed in Phase 1.

## Measured baseline

Four successful pull-request CI runs, selected from recent successful PR runs, not a representative long-term sample. Workflow elapsed time is updated_at minus created_at; job time is completed_at minus started_at. Setup is the sum of steps whose names match install or setup.python (case-insensitive); this is a proxy, not a cache hit measurement. Values rounded in minutes. All 35 jobs succeeded in each sample.

| Run | Elapsed | Job minutes | Setup minutes | Longest job (notebooks) |
| --- | ---: | ---: | ---: | ---: |
| [49645993356](https://github.com/tanakakao/robotorchan/actions/runs/49645993356) | 24.25 | 111.97 | 22.50 | 24.20 |
| [49639564981](https://github.com/tanakakao/robotorchan/actions/runs/49639564981) | 23.65 | 101.20 | 22.65 | 23.30 |
| [49639489188](https://github.com/tanakakao/robotorchan/actions/runs/49639489188) | 31.80 | 116.28 | 21.38 | 24.77 |
| [49624624542](https://github.com/tanakakao/robotorchan/actions/runs/49624624542) | 23.48 | 117.01 | 22.30 | 23.42 |
| Mean | 25.80 | 111.62 | 22.21 | 23.92 |

These cumulative job minutes are not billed minutes or serial waiting time. Setup represents about 20% of summed job durations, but less than one minute of the typical critical-path notebook job. Queue delays and concurrent runner availability are not isolated here. One run has a roughly seven-minute gap between workflow elapsed time and the longest individual job duration; do not attribute it to a specific cause without measuring job start times.

| Job | Mean minutes |
| --- | ---: |
| notebooks | 23.92 |
| test (3.12) | 13.67 |
| test (3.13) | 13.23 |
| test (3.11) | 11.10 |
| case-studies | 8.64 |
| temporal-real-data-benchmark | 4.77 |
| temporal-scalability-benchmark | 3.79 |
| package | 0.98 |

## Workflow inventory

The main [CI configuration](../../.github/workflows/ci.yml) has 2,423 lines (118,479 bytes), 33 job definitions and 35 expanded jobs (three Python versions for test). All jobs run on pull requests and pushes to main, with no job-level change gates or dependencies. Existing concurrency cancels superseded runs. No explicit pip cache configuration was found in the 12 workflow files. The main workflow contains 21 benchmark jobs (14 physics/ColaBO, one decoupled, six temporal), seven notebook/case-study jobs, three optional-dependency jobs, package and test. The notebook runner executes its 108 default notebooks serially; the runner already supports repeated --only arguments. Two additional slow and 29 excluded notebooks are listed separately. Case studies use a separate invocation. Some targeted notebook jobs may overlap default/full runs; compare manifests and options before removing any check.

| Workflow | Trigger at baseline |
| --- | --- |
| ci.yml | PR, push main |
| documentation-links.yml | PR, push main |
| notebook-schema.yml | PR/push filtered to notebooks, validator and workflow |
| combinatorial-bo-benchmark.yml | PR filtered to its own workflow file, manual |
| notebook-full.yml | weekly, manual |
| benchmark-empirical-full.yml | manual |
| benchmark-empirical-report-recovery.yml | manual |
| binary-gp-al-epoch-sensitivity.yml | manual |
| binary-gp-al-evidence.yml | manual |
| cross-library-benchmark.yml | manual |
| empirical-benchmark.yml | manual |
| publish.yml | published release |

Branch API reported main protected=false, required checks empty, and repository rulesets list empty at inspection. Detailed branch-protection endpoint returned HTTP 403; inherited rules and effective settings cannot be independently certified. Verify repository settings before changing check names, triggers or merge requirements. Do not modify protection settings in this phase.

## Proposed implementation priorities

1. Phase 2: enable pip download caching with Python/platform/dependency-aware keys, preserve the CPU PyTorch index and optional extras, and keep package installation from the current checkout. Do not cache installed editable project environments. Compare warm and cold runs and cache restore/save overhead. Consolidate repeated environment setup only when inputs are equivalent.
2. Phase 3: prioritize notebook runtime and core test runtime, not simply the number of jobs. Measure pytest durations and per-notebook execution time. Evaluate balanced parallel shards with bounded concurrency and an always-running aggregation gate. Use representative smoke tests for fast feedback; retain full core and integration coverage before merge for relevant code changes. Changes to shared models, acquisition, optimization, registry, packaging, CI, or unknown paths default to full validation. Documentation-only shortcuts require verified classification. Keep existing checks until the replacement is verified; no unconditional success on omitted/failed required work.
3. Phase 4: centralize common benchmark setup and manifest-driven execution; retain scientific protocols, seeds, assertions, artifact provenance and failure semantics. Preserve full notebook/case-study and benchmark execution on appropriate pre-merge, scheduled, manual and release gates. Avoid duplicate runs only after confirming equivalent coverage.
4. Phase 5: compare matched revisions and trigger classes; report median and p90 wall-clock time, total job minutes, setup time, queue delay, failure detection and test/manifest coverage. Compare at least five successful comparable runs per configuration when practical, report sample size and cold/warm caches separately, and track canceled/failed runs separately. A 3–5 minute fast-feedback target is provisional, not a demonstrated full-suite runtime. Initial full CI target is a measurable improvement without coverage loss; revise based on timing data.

## Acceptance and limitations

Phase 1 captures a reproducible source revision, run IDs, observed job timing, workflow triggers, duplicated setup and protection visibility. No workflow or scientific test changes are included. A larger timing sample, per-test/notebook profiling, cache-hit evidence and effective required-check confirmation remain outstanding for subsequent phases. Do not claim improved runtime until measured after implementation.
