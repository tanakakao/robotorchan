# Inverse problems development instructions

These instructions supplement repository-wide guidance for this development topic.
Read all six planning documents in this directory before implementation. When working
outside this directory, explicitly follow these instructions as part of the task prompt.
Inspect CONTRIBUTING.md, docs/development/README.md and applicable internal contracts.
Start from latest main. Audit existing calibration and other public APIs before adding
new code. Preserve compatibility, use public BoTorch APIs, avoid monkey patches and
unnecessary dependencies. Implement, test, commit and open one coherent PR per phase;
do not stop at a plan unless blocked. Update implementation-status.md with evidence.
Use existing CI, formatting, notebook and benchmark infrastructure. Report blockers,
negative results and unrun checks accurately. Do not merge without user direction.
Use English code/API identifiers and follow existing documentation language conventions.
