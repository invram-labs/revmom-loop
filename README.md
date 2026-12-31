# RevMomLoop

**Memory-Efficient Full-Depth Training of Looped Transformers via Anchored Momentum Reversibility**

Christopher J. H. Christensen, [InVRAM Labs](https://invram.ai) · v0.4.0 · [Clear BSD license](LICENSE)

RevMomLoop changes a shared Transformer block's residual update to a momentum recurrence. During backpropagation, it reconstructs intermediate states and recomputes one block per step. This retains paths through all recurrent iterations without keeping a graph for each one. The model uses the full feature width. Its dynamics differ from an ordinary Euler residual update.

[Read the paper](https://github.com/invram-labs/revmom-loop/releases/download/v0.4.0/RevMomLoop_InVRAM_Labs_2026.pdf) · [Reproduce the follow-ups](experiments/README.md) · [Inspect the checkpoint comparison](receipts/rtx4060_checkpointing.json)

At 128 iterations on the RTX 4060, anchored reversal used **186.6 MiB and 573 ms** for one forward and backward pass. Segmented checkpointing of the same momentum recurrence used **717.1 MiB and 727 ms**. Nested checkpointing used 230.4 MiB and 1,005 ms. These are medians of three synchronized timings for one shape without the optimizer. With only two iterations, the ordinary full graph was faster.

### What did extra loops do?

- On permutation tracking, a tenfold learning-rate drop at the transition to 64 operations stabilized three full-depth runs. Increasing inference depth from 64 to 128 then extended the mean per-position 90% accuracy horizon from 70.3 to 95.7 operations. The equal-time truncated control moved from 62.3 to 65.3. Accuracy on the 128th operation was still only 18.65% for full depth.
- On an 8.36M-parameter WikiText-103 model, all methods achieved their lowest perplexity at 16 loops. Reversal stayed within 0.73% of ordinary full backpropagation in the two-seed means across five depths. With four CUDA graphs cached per method, it used 85.3% less peak PyTorch allocation and took 30.3% longer during timed training. These results concern prediction on held-out text.

## Install and test

Use Python 3.10 or newer and a PyTorch build compatible with your GPU. The CPU checks work without a corpus or CUDA.

~~~sh
python -m pip install -e .
python -m unittest discover -s tests -v
python reproduce_checkpoint_and_bpe.py --cpu-selftest
python benchmark_checkpointing.py --cpu-smoke --out cpu_check.json
~~~

### Use the shared block

~~~python
import torch
from revmom_loop import RevMomLoopedBlock

device = "cuda" if torch.cuda.is_available() else "cpu"
core = RevMomLoopedBlock(
    d=192, n_heads=4, num_iters=128, input_injection=True,
    unit_gain=True, anchor_every=24, use_bf16=False,
).to(device)
x = torch.randn(2, 64, 192, device=device, requires_grad=True)
loss = core(x).square().mean()
loss.backward()
print(x.grad.norm().item())
~~~

## Reconstruction and precision

The two state tensors are hidden state `x` and velocity `v`. With `v_0 = 0`, a learned per-channel damping parameter and a shared block increment `F`, each iteration applies

~~~text
v_next = beta * v + alpha * F(x, x0, r)
x_next = x + v_next
~~~

Unit-Gain ties `alpha = 1 - beta`. Free-Alpha learns a separate positive step scale. In real arithmetic the inverse first recovers `x = x_next - v_next` and then calculates `v = (v_next - alpha * F(x, x0, r)) / beta`. The operator reuses the local block evaluation for the vector–Jacobian product. The full-depth gradient is for this momentum model. Use `forward_reference` to compare it to ordinary autograd on the same model.

- **Storage.** At fixed batch, sequence length and width, the local workspace is constant in depth. The code stores `floor((R-1)/K)` internal FP32 state pairs, so overall state storage is `O(1 + R/K)`. At fixed anchor period K the extra storage grows linearly with R. At B=6, T=2048 and D=1024 one anchor costs 96 MiB. Three at K=32 account for exactly 288 MiB of the increase through R=128.
- **Numerics.** Reconstruction is sensitive to rounding and block arithmetic. Use deterministic replay. Unseeded dropout is unsuitable. The inverse damping factor alone does not bound the error of the complete nonlinear system.
- **Evidence.** The original RTX 3060 gradient probe ran the block in FP32. Its maximum observed relative L2 error was 6.82e-5. Forward equality and a cosine rounded to 1.0000000 do not imply identical backward gradients.

At R=128 in a separate [RTX 4060 initialization check](receipts/rtx4060_precision.txt), the measured relative L2 errors across three seeds were as follows. These are percentages.

| Block arithmetic | Anchor interval | Unit-Gain | Free-Alpha |
|---|---:|---:|---:|
| FP32 | 24 | 0.00044–0.00057% | 0.00282–0.00506% |
| BF16 autocast | 24 | 0.120–0.303% | 0.348–0.880% |
| BF16 autocast | 32 | 0.376–0.754% | 1.444–3.112% |
| FP32, anchors disabled | none | 110.2–130.4% | 101.5–111.1% |

Run `python check_precision.py` on a BF16-capable CUDA device. It compares both arms with ordinary autograd on their own forward equations, including the input gradient. The no-anchor setting is a stress test. Choose an interval by measuring gradient error for your intended model and task, including after training.

## Compare activation-saving schedules

~~~sh
python benchmark_checkpointing.py --out measured_checkpointing.json
python reproduce_grad_and_vram.py
~~~

The first command compares per-step, segmented and nested checkpointing for both Euler and momentum updates, plus anchored reversal for momentum. It uses FP32 states, BF16 block autocast, one untimed warm-up and three synchronized timed iterations per cell. Inputs, targets and starting weights match within each family. Timings cover forward and backward without an optimizer. The optional `--large` configuration uses D=1024, T=2048 and a 32,768-entry vocabulary. It can exhaust the memory of an 8 GB GPU. Allocation failures are recorded.

Ordinary segments of length `ceil(sqrt(R))` retain segment boundaries and the local graph for one replayed segment. This gives square-root storage with approximately one extra traversal. The nested variant checkpoints each internal step as well. Replay counts measure block entries. Non-reentrant checkpointing can stop before the end of a block.

[Measured RTX 4060 results](receipts/rtx4060_checkpointing.json) at 128 iterations, B=8, T=256, D=384, six heads and V=256. Timings are the median of three synchronized passes.

| Recurrence | Schedule | Peak MiB | Median ms | Backward block entries |
|---|---|---:|---:|---:|
| Euler | Per-step | 488.4 | 733.7 | 128 |
| Euler | Segmented | 619.6 | 673.2 | 128 |
| Euler | Nested | 160.9 | 996.1 | 245 |
| Momentum | Per-step | 876.4 | 757.2 | 128 |
| Momentum | Segmented | 717.1 | 726.9 | 128 |
| Momentum | Nested | 230.4 | 1005.4 | 245 |
| Momentum | Anchored reversal | 186.6 | 572.6 | 128 |

### When does reconstruction help?

At shallow depths the fixed workspace can cost as much as the activations it replaces. The [short-depth run](receipts/rtx4060_short_depth.json) uses the same compact momentum model and seven timed repetitions per cell. Use `python short_depth.py short.json` on a CUDA GPU to repeat it. Each cell gives peak MiB and median milliseconds for a forward and backward pass.

| Loops | Full graph | Per-step | Segmented | Anchored reversal |
|---:|---:|---:|---:|---:|
| 1 | 101.4 / 6.2 | 93.9 / 8.9 | 93.9 / 9.1 | 125.6 / 7.7 |
| 2 | 156.0 / 9.6 | 106.5 / 15.3 | 144.6 / 14.4 | 154.1 / 13.8 |
| 4 | 264.1 / 15.2 | 127.9 / 31.3 | 159.5 / 25.3 | 154.1 / 24.3 |
| 8 | 480.4 / 31.4 | 153.4 / 53.0 | 217.1 / 57.5 | 154.1 / 40.7 |
| 16 | 912.9 / 59.0 | 199.9 / 100.3 | 273.2 / 101.4 | 154.1 / 84.6 |
| 32 | 1777.9 / 111.3 | 298.4 / 189.7 | 388.2 / 188.4 | 162.2 / 144.7 |

The crossover depends on shape, block design, arithmetic and hardware. These are single-GPU measurements. They do not measure inference latency or predict savings on a distributed model.

The older [RTX 3060 measurements](receipts/revmom_hardened_checkpoint_and_bpe_3060_receipt.json) include both compact and large configurations. The historical fields named `*_mb` are binary MiB. The incremental peak is peak allocated memory minus a measured static baseline and includes temporary buffers and gradients. Historical identifiers are preserved to allow auditing the original records.

## A public WikiText-103 reproduction path

Once the optional dependencies are installed, the second command downloads, validates, tokenizes, trains and evaluates all six arms. The graph option captures only the forward and backward passes and checks replay against eager gradients before training.

~~~sh
python -m pip install -e '.[public]'
python reproduce_public_bpe.py --cuda-graphs
~~~

- **Prepare only** with `python reproduce_public_bpe.py --prepare-only`. For a small end-to-end CPU test, use `--smoke`. A smoke run is not a benchmark. Use `--dir` for a different dataset cache and `--offline` to require local shards.
- **Inputs.** The source is [Salesforce WikiText, pinned revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1). The script fetches the first training shard and the validation shard, about 158 MB total. See the [dataset card](https://huggingface.co/datasets/Salesforce/wikitext) for attribution and the dataset license. The code license does not cover the dataset.
- **Tokenizer.** A byte-level BPE tokenizer is fit on the first 32,768 nonempty training lines. Each nonempty line ends with an explicit end-of-line token. There are 16,384 vocabulary entries. The benchmark takes 2,097,152 training tokens and 65,536 validation tokens. A [manifest](receipts/public_corpus_manifest.json) pins the input, tokenizer and token-stream hashes. The loader checks the metadata and token IDs. No corpus shards, tokenizer files, model weights or external tokenizer credentials ship with the repository.
- **Schedule.** Six models, three seeds (42, 777, 2026), 400 updates per arm, R=24, B=8, T=128, D=384 and six heads. Paired arms use the same training offsets and compatible initializations. At length 128 the evaluation uses the first 8,192 target tokens of the validation split. At length 512 it uses the first 12,288. Compare arms within each column because the evaluation spans differ. Both evaluations retain 24 recurrent iterations. To measure the same recipe in eager mode omit `--cuda-graphs`. The script writes a temporary progress file after each arm. Only the final JSON contains a complete benchmark. Graph-mode allocation counters can reflect retained memory from earlier CUDA graphs. Use the independent schedule benchmark for memory comparisons.

[Public WikiText-103 run](receipts/rtx4060_public_bpe.json) on an RTX 4060, mean perplexity across all three seeds. This is a separate benchmark from the mixed-corpus record below.

| Arm | T=128 | T=512 |
|---|---:|---:|
| Full Euler | 573.90 | 554.86 |
| Per-step checkpoint | 573.90 | 554.86 |
| Last eight | 967.07 | 939.37 |
| Half-width RevNet | 587.57 | 568.50 |
| Unit-Gain | 545.25 | 530.25 |
| Free-Alpha | 561.17 | 546.44 |

### Historical mixed-corpus experiment

The original Table 3 used a separate mixed corpus. The original text and pretokenized shards are not distributed. A new WikiText run cannot recreate those numbers. The original measurement record remains available for auditing. `reproduce_checkpoint_and_bpe.py` requires `--corpus-dir` for real training and never silently substitutes synthetic data. Its synthetic stream is restricted to `--cpu-selftest`.

| Arm | T=128 PPL | T=512 PPL | Wins vs full Euler at 128 | Wins at 512 |
|---|---:|---:|---:|---:|
| Full Euler | 295.32 | 275.66 | – | – |
| Per-step checkpoint | 295.32 | 275.66 | 0 (three ties) | 0 (three ties) |
| Last eight | 489.05 | 466.64 | 0/3 | 0/3 |
| Half-width RevNet | 299.72 | 285.99 | 0/3 | 0/3 |
| Unit-Gain | 281.57 | 262.92 | 3/3 | 3/3 |
| Free-Alpha | 291.52 | 270.69 | 2/3 | 3/3 |

Free-Alpha at seed 777 and T=128 measured 284.17 versus 283.98 for full Euler. The difference was +0.19 perplexity. The two model families have different forward dynamics. Only an identical recurrence isolates the effect of an activation-saving algorithm.

## Testing longer chains

The [original WikiText-2 and state-tracking records](receipts/exp_i_revmom_looped_receipt.json) show why average accuracy can be misleading. Free-Alpha reached 29.76% across all positions but 16.34% on the last eight, close to the 16.67% chance level. These are historical results, not the new curriculum experiment.

The [scaled protocol](S3_PROTOCOL.md) uses 425,216 parameters, independent mastery gates and held-out 128-loop inference. It compares full-depth training with two checkpoints of the same truncated recurrence. See [accuracy by inference depth and operation count](receipts/s3/RESULTS.md) for the individual seeds and their means. The controls match updates or elapsed update time. They do not match tokens, because the curriculum adapts separately.

The 90% horizon (H90) is the longest **contiguous** prefix for which every position is at least 90% correct. The three horizon values are in seed order 42 / 777 / 2026. The last two columns average accuracy at one position across those seeds. The original tracker has no start token. Identical repeated operations make the first two outputs indistinguishable in real arithmetic. If all first operations are classified correctly, position two has a population ceiling of 86.11%. This makes H90 uninformative for this encoding. The [36-pair audit](receipts/s3/pairs.csv) and [individual positions](receipts/s3/positions.csv) provide the relevant diagnostics.

| Method | H90 at 64 loops | H90 at 128 loops | 16 operations at 64 | 16 operations at 128 |
|---|---:|---:|---:|---:|
| Full depth | 0/1/1 | 0/1/0 | 46.88% | 45.61% |
| Last 8, equal steps | 1/1/0 | 0/1/0 | 40.58% | 38.48% |
| Last 8, equal time | 1/1/1 | 1/1/1 | 71.61% | 70.56% |

See the [complete grid](receipts/s3/summary.csv) and [training budgets](receipts/s3/budget.csv).

### First follow-up with a start marker and unchanged learning rate

The follow-up adds a learned start vector and evaluates the three paired seeds on a fresh test bank. It was designed after discovering the first experiment’s symmetry. Both arms keep the 5,000-update budget for the equal-step comparison. Time matching is separate. At 128 inference loops, the mean accuracy at position 32 was 15.93% for the full-depth arm, 49.85% for the equal-update control and 50.18% for the equal-time control. None of the three full-depth models increased H90 from 64 to 128 loops. Several runs lost short-prefix skills after advancing through the curriculum. This comparison is exploratory and does not isolate the cause of the instability.

| Method | H90 at 64 loops | H90 at 128 loops | 16 operations at 64 | 16 operations at 128 |
|---|---:|---:|---:|---:|
| Full depth | 0/0/0 | 0/0/0 | 16.98% | 16.83% |
| Last 8, equal steps | 23/38/2 | 21/34/1 | 72.13% | 71.13% |
| Last 8, equal time | 0/29/20 | 0/30/1 | 72.59% | 63.40% |

See [individual seeds and positions](receipts/s3_marked/RESULTS.md), [time and token budgets](receipts/s3_marked/budget.csv) and [the pair check](receipts/s3_marked/pairs.csv).

### Follow-up with a learning-rate reduction

The [schedule study](experiments/README.md) re-evaluates the original models and the three reruns on a shared, newly sampled test bank. Each arm reduces its learning rate from 0.0015 to 0.00015 on reaching the 64-operation stage. The [per-seed measurements](experiments/tracking/tables/by_seed.csv) include both schedules. The [restart control](experiments/transition/data/summary.csv) shows that ordinary autograd can also lose the previously learned skill. The small trials do not prove that a single mechanism caused the instability.

## Scope and licensing

This release covers the standalone research implementation and its measurements. The [Clear BSD license](LICENSE) grants no express or implied patent rights. For questions contact [InVRAM Labs](mailto:hello@invram.ai).
