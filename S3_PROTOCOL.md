# A held-out depth test on ordered permutations

The benchmark asks whether more iterations extend the length of an operation chain that one frozen model can solve reliably. It also tests whether access to gradients through the entire recurrence changes that answer. It is a small synthetic diagnostic. Permutations can be composed in parallel, so chain length is not a count of necessary serial reasoning steps.

## Reproduce

Run these commands from the repository root on a CUDA GPU with PyTorch installed. The destination must be new. The default run uses three training seeds and no external data.

```sh
python reproduce_s3.py --out local-s3
python summarize_s3.py local-s3
```

The optional `--weights` flag saves local PyTorch state dictionaries. The optional `--eager` flag disables CUDA graphs. This changes the time budget and is a distinct measurement. The published configuration uses graphs. In graph mode each new length and training depth is checked on two batches against eager autograd before timing. Each arm trains by replaying its own forward and backward computation and performing gradient clipping and AdamW outside the graph.

## Fixed choices

Each token denotes a uniformly sampled permutation of three objects. Given a prefix of length h, the label is the ordered composition of the first h operations. There are six possible answers. Under uniform guessing the expected accuracy is one sixth. The model receives permutation IDs and uses causal attention. It never receives target states as inputs.

- The model has 425,216 parameters. It uses one shared causal block, width 176, two attention heads, input injection, unit gain, FP32 arithmetic and a saved state pair every 24 loops. The initial damping is 0.88.
- Batches contain 64 sequences. Every four consecutive updates use a shuffled permutation of 8, 16, 32 and 64 loops. No loss is attached to an intermediate loop. The training objective is cross-entropy over all prefix positions after the selected final iteration.
- The full arm and the truncated arm start from the same state for each seed. They draw paired random tapes and depth schedules. The truncated arm detaches both the hidden state and velocity before the last eight iterations. It preserves the input injection during the differentiable suffix. This is a control on the same momentum recurrence, not the original Huginn architecture.
- The curriculum starts with four operations. Every 200 updates each arm independently measures final-position accuracy at 64 loops on a fixed, separate bank of 1,024 validation sequences. The next length is twice the current length, up to 64, after a score of at least 90%. The promotion is irreversible. It tests one position at that update and does not guarantee retention of earlier skills. The two arms can therefore process different lengths and token counts at the same update.
- AdamW uses a linear 200-update warm-up to 0.0015 followed by a constant rate, weight decay 0.01, default moment coefficients and gradient clipping at norm one. The learning-rate schedule does not depend on the eventual number of updates.
- Seeds 42, 777 and 2026 each yield a 5,000-update full-depth model, the truncated model at the same update and a continuation of that truncated model to the same cumulative training time. Timing covers synchronized groups of four forward, backward and optimizer updates. It excludes validation, graph setup, data generation and checkpoint writing. Time matching is hardware-specific. It does not equalize FLOPs. The final group can cross the budget by a fraction of a second.
- No validation checkpoint is selected for test performance. All three decisions for a seed are fixed before any 128-loop inference. The test bank consists of 4,096 new sequences of length 128, shared across models and seeds. Test inputs may include short prefixes that recur by chance. Readouts at 8, 16, 32, 64 and 128 iterations come from a single trajectory per batch with frozen parameters. A 128-loop test and a 128-operation input are two independent quantities.

## Interpretation

The primary measure H90 is the largest h for which **every** position from 1 through h is at least 90% correct. If the first position fails the threshold, H90 is zero. Report the 64-to-128 change in H90 for every seed and compare both controls. Use single-position accuracy at 4, 8, 16, 32, 64 and 128 operations as diagnostics. An isolated correct long prefix does not establish a reliable algorithm. Training at variable depths and testing the same weights is distinct from training five separate fixed-depth models.

The raw CSV files give the percentage correct for every prefix length. The JSON records include measured time, token counts, validation trajectories, training depths and relative gradient errors against ordinary autograd on a small, post-training test batch. Paired differences and standard errors in percentage points refer to the shared test examples within a seed. The same examples are reused across seeds. The summaries do not treat them as three independent test sets.

For seed 777 the original truncated trajectory was interrupted after the equal-update checkpoint. The control was rerun from the same initialization. Its 5,000-update state digest matched the first run exactly. The recorded time-matched continuation uses the rerun's measured times against the original full-depth budget. The full-depth checkpoint did not change.

## Why the original H90 has a ceiling

After training began, we identified a limitation of the original task encoding. There is no start token. The block applies rotary positions only to queries and keys. On an input starting with two identical operations, the value vectors at both positions are equal. Every attention-weighted average of those values returns the same vector in real arithmetic. The feedforward block, input injection and momentum update also preserve the equality. By induction the first two outputs are identical at every depth. Numerical rounding can perturb this equality.

For an operation a, the two required labels are a and a². They differ for each of the five nonidentity elements. On uniformly distributed inputs, a deterministic classifier must classify all six first tokens correctly to reach 90% at position one. It then misses at least five of the 36 ordered pairs at position two, giving a population ceiling of 31/36 (86.11%) under the symmetry. H90 therefore cannot distinguish strong long-prefix behavior on this encoding. We retain its original definition for transparency. Single-position accuracies use the full bank, including repeated tokens. The farthest position reaching 90% in positions.csv is an exploratory statistic and may skip easier positions.

After training with `--weights`, run `python audit_prefixes.py local-s3` on CPU to verify state digests and enumerate all 36 two-operation inputs at five depths. The finite-precision audit is distinct from the argument in real arithmetic. It uses short inputs on CPU and may differ slightly from the full-length CUDA evaluation.

## Follow-up with an explicit start marker

The optional `--bos` variant is a separate follow-up devised after inspecting the original runs. It prepends a learned 176-dimensional vector, initialized after all shared parameters, and excludes its output from the loss and every accuracy measurement. All six operation classes remain unchanged. This gives 425,392 parameters. Reported lengths and token counts exclude the marker. Validation uses the same independent validation bank. For this follow-up, the new test seed is 8888402. Never pool the two encodings in a single summary.

~~~sh
python reproduce_s3.py --bos --weights --out marked-s3
python summarize_s3.py marked-s3
python audit_prefixes.py marked-s3
~~~
