# Theorem 3.1 in Lean 4

This project accompanies *Deep Conditional Distribution Learning: Non-asymptotic Theory, Inference, and an Application to Optimal Individualized Treatment Rules* by Qiyue Huang. Equation and page numbers refer to the December 29, 2026 manuscript.

**Scope.** The main result is the conditional proof of the stochastic term in Theorem 3.1, from Lemmas L2 and L3 through (A3.20). Start with [network_A320](DCDL31/Network.lean#L58) for the full list of inputs and [A320](DCDL31/A320.lean#L94) for both inequalities. The project also contains the endpoint analysis, the L1 comparison bound and part of L4. A derivation of the whole theorem directly from A1 and A2 remains open.

## Reproduce the checks

Install [Git](https://git-scm.com/downloads) and [elan](https://github.com/leanprover/elan#installation). Ensure `lake` is on your PATH. Elan reads [lean-toolchain](lean-toolchain) in the project directory and installs Lean 4.35.0 when needed. The first run requires internet access to download the toolchain and dependencies.

```sh
git clone --single-branch --branch lean/theorem-3.1 https://github.com/Huang-qy-Chi/Deep-Conditional-Density-Learning.git
cd Deep-Conditional-Density-Learning/Lean/Theorem3.1
git rev-parse HEAD
lake exe cache get
lake build
lake env lean Audit.lean
```

Record the commit printed by `git rev-parse HEAD` when reporting a result. For a [ZIP download](https://github.com/Huang-qy-Chi/Deep-Conditional-Density-Learning/archive/refs/heads/lean/theorem-3.1.zip), extract the archive and run the last three commands inside `Lean/Theorem3.1`. Git is still needed to fetch Lake dependencies. The cache command fetches compiled Mathlib artifacts to speed up the build. If that cache is unavailable, Lake can build from source, which takes longer.

**Automated check.** With Python 3.9 or later, run `python verify.py` (or `python3 verify.py`) after the cache step. The script uses the standard library, runs the build and audit, checks the declaration register, and exits with a nonzero code on failure. A successful run ends with

```text
PASS: 31 declarations checked. No axioms outside the allowlist.
```

The raw audit prints one `#print axioms` report for each declaration in [Audit.lean](Audit.lean). The allowed foundational axioms are `propext`, `Classical.choice` and `Quot.sound`. A proof using `sorryAx` fails the automated check. The hypotheses in a theorem's signature are separate from its axiom report. See [proof_obligations.json](proof_obligations.json) for declaration names, file locations and external inputs.

## Proof guide

| Manuscript | Lean source | What to check |
| --- | --- | --- |
| Appendix A and L1 | [Endpoint](DCDL31/Endpoint.lean), [Core](DCDL31/Core.lean), [Bounds](DCDL31/Bounds.lean#L147) | Density normalization, excess-risk identity, curvature and oracle inequality |
| L2, S10–S12 | [Ghost](DCDL31/Ghost.lean#L125), [Dense](DCDL31/Dense.lean#L83) | Product samples, Chebyshev comparison and countable witnesses |
| L3, S12–S14 | [Relative](DCDL31/Relative.lean#L76) | Squared-loss covers and relative-deviation events |
| (A3.19), S15–S18 | [Signs](DCDL31/Signs.lean), [Swap](DCDL31/Swap.lean#L64) | Sample swaps and conditional sums over sign vectors |
| S18–S20 | [Path](DCDL31/Path.lean), [Transfer](DCDL31/Transfer.lean#L55), [Entropy](DCDL31/Entropy.lean#L94) | Path integral, transfer to loss covers and uniform entropy bound |
| (A3.20), S19–S20 | [Tail](DCDL31/Tail.lean#L75), [A320](DCDL31/A320.lean), [Network](DCDL31/Network.lean) | Tail integration, recentering, clipping and the network bound |
| L4, S4 | [Bounds](DCDL31/Bounds.lean#L16) | Projection contraction and the limit over shrinking open strips |

The sign argument uses two one-sided events and a hyperbolic-cosine bound. It yields a prefactor of 2 in (A3.19), which implies the manuscript's bound with prefactor 4. The path estimate uses a linear upper bound on the square root and retains the same covering radius.

## Assumptions to inspect

- **Probability and entropy.** [Gyorfi116](DCDL31/Relative.lean#L24) states the relative-threshold 1/2 case of Györfi et al. (2002), Theorem 11.6. [Packing94](DCDL31/Network.lean#L47) uses the internal-cover form of Theorem 9.4 in [Gyorfi94](DCDL31/Entropy.lean#L18). Both are explicit hypotheses.
- **Network complexity.** The raw-class pseudodimension bound and the architecture inequality from Bartlett et al. (2019) enter as `hraw` and `hBartlett`. The proof handles clipping and translation. A uniform rate requires the supplied complexity constant to hold across architectures.
- **Model and sampling.** The joint law, endpoint envelopes, projection, measurable candidate losses, integrable fitted deviation and base loss, and pointwise approximation by a countable subclass are inputs. For (A3.20), take the base loss to be the true single-observation negative log-likelihood.
- **Remaining approximation step.** The concrete ReLU approximation from Jiao et al. (2023), Theorem 3.3, is an input to the L4 argument. The earlier [revised31](DCDL31.lean#L47) has its own finite-net assumptions. The new stochastic proof is a separate result.

## Environment and license

The only direct Lake dependency is Mathlib v4.35.0, pinned to `56a005855ea17e0b0958f73ec801ae140b0a1679`. [lake-manifest.json](lake-manifest.json) fixes the transitive revisions. Keep this file unchanged for replication. No training data, Python research environment or local package links are required.

This repository's code is distributed under the [MIT License](../../LICENSE). Dependencies retain their own licenses.
