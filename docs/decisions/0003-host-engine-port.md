# Decision 0003 — Port PTQ1_0 and QSA into the maintained fork

- **Date:** 2026-12-05
- **Status:** accepted
- **Supersedes:** the "port later" assumption in 0002; the base repository is unchanged.

## Context

Decision 0002 chose `E:\Projects\llama.cpp` (`flufy3d/llama.cpp`) as the host
runtime base and expected the PrismML QSA patch to be portable. Measurement on
2026-12-05 showed that this is not a drop-in:

- `flufy3d/llama.cpp` at `04134d65f` has `qwen35` and MTP, but it has **no
  `GGML_TYPE_PTQ1_0`** (Prism type 143, group-128 ternary). It also has no
  Qwen3.5 QSA indexer path.
- The published engine patch (`patches/bonsai-qsa-engine.patch`, SHA256
  `1a564f20…b4917`) applies cleanly to `PrismML-Eng/llama.cpp` `prism` at
  `ba8becbe…4417` and not to the maintained fork: `git apply --check` fails in
  six existing files.
- The Prism branch contains the missing codec in three commits: `67c1af28b`
  (`Q2_0_g128`), `8bbb28b76` (rename to `PQ2_0`), and `01fd9521c` (`PTQ1_0`,
  CPU `vec_dot`, ftype plumbing, tests).
- The fork is used by several projects on this machine. Creating a second
  long-lived engine checkout just for TritFabric would fragment fixes and was
  explicitly rejected by the project owner.

## Decision

1. **The maintained fork remains the single host engine.** All PTQ1_0/QSA work
   lands in `E:\Projects\llama.cpp`; no second engine directory is kept.
2. Port the three Prism codec commits onto a **feature branch**
   (`feat/bonsai-qsa-ptq1`) and apply the QSA engine patch there, resolving
   conflicts with `prism/qsa-cpu-m1` as the reference. Keep third-party commit
   authorship and patch SHA256 in the commit messages.
3. CPU is the authoritative backend for this project. The port must build and
   run with `GGML_CUDA=OFF`; GPU backend code from the patch is carried where it
   applies but must not block the CPU build.
4. Push the feature branch to `origin`. Merge to `master` only after the CPU
   smoke test and the model's short-context run pass; other projects consume
   `master`, so an unverified merge is not acceptable.
5. Delete the temporary `E:\Projects\llama-prism` reference clone once the port
   builds and passes the same smoke test. Until then it is read-only reference.

## Consequences

- Every experiment pins `flufy3d/llama.cpp` commit + the QSA patch SHA256, as
  required by the plan.
- The port carries upstream Prism code into a shared fork. Reviewers must check
  that non-Bonsai models still build; the first gate is a CPU build and the
  `test-ptq1_0-element-map` test.
- If Prism later merges these commits upstream, re-sync rather than maintain a
  divergent copy.
- GPU QSA kernels remain unverified on this machine; they are not a deployment
  dependency.

## Rejected alternatives

| Alternative | Why rejected |
|---|---|
| Use the Prism clone as the product engine | second engine directory; fragments fixes; owner requirement |
| Apply the QSA patch to the fork without PTQ1_0 | cannot load the model (no type 143) |
| Cherry-pick the whole Prism branch | 671 commits, vendor merges, clobbers the fork's backbone work |
| Wait for upstream to merge PTQ1_0 | blocks M1; no schedule |
