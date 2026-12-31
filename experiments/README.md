# Reproduce the follow-up experiments

Sections 8–11 of the preprint report a permutation curriculum, a short restart at the difficult transition, and a separate next-token experiment. The tables provide individual seeds and timings. Raw text, token IDs, trained weights and optimizer states are generated locally.

## Check the results on CPU

From the repository root, run these commands in a clean Python environment. The checks use the Python standard library. Plotting also needs Matplotlib and NumPy.

~~~sh
python3 -B experiments/figures.py --check
python3 -m pip install matplotlib numpy
python3 -B experiments/figures.py --out local-plots
~~~

[Tracking measurements](tracking/tables/by_seed.csv) give a row per schedule, seed, method and depth. The published follow-up uses the rows marked rerun. [Language results](language/tables/scores.csv) report all four snapshots at all five depths. Each line in the right panel of Figure 3 corresponds to one frozen model. Each bar in Figure 4 is 100 times the ratio of the two mean perplexities minus 100. The code averages perplexities over seeds after scoring each run.

## Train from scratch

The commands below assume a Linux shell, a recent CUDA-capable PyTorch build and one visible GPU. The recorded runs used PyTorch 2.11.0 with CUDA 13.0. Use Python 3.12 and keep assertions enabled. After installing the correct PyTorch build, run this setup once at the repository root. Keep the same shell for the following commands.

~~~sh
python3 -m pip install -e '.[public]'
export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1
~~~

Use fresh output directories. Each block starts from the repository root and runs in its own subshell. GPU arithmetic and timing affect optimization, curriculum progress and the update count in the timed control. Identical metrics across machines are not guaranteed.

### Permutation curriculum on the RTX 4060

~~~sh
(
  set -e
  cd experiments/tracking
  python3 reproduce_s3.py --out repeat/baseline --promoted-lr 0.0015
  python3 reproduce_s3.py --out repeat/rerun --promoted-lr 0.00015
  python3 verify.py --root repeat --cpu-check
  python3 evaluate.py --root repeat
  python3 report.py --root repeat
)
~~~

A learned start vector precedes 4, 8, 16, 32 or 64 permutation symbols. The 425,392-parameter tracker uses batch size 64 and two heads at width 176. We train at 8, 16, 32 and 64 loops in randomly ordered groups of four updates. All positions receive equal loss weight. At intervals of 200 updates, each arm independently advances when the final position at 64 loops reaches 90% validation accuracy. The rate changes only when a run enters the 64-operation stage. The optimizer state is preserved. The equal-step seed-42 control did not reach that stage before update 5,000.

The two schedules share initialization, data tapes and the first stages of training. The baseline models came from the earlier start-marker experiment. For this comparison, both schedules were evaluated again on the same 4,096 newly sampled chains of length 128 at seed 8888403. The earlier [start-marker results](../receipts/s3_marked/RESULTS.md) use a different test bank. Small changes between the tables are expected.

H90 counts consecutive positions from the start for which each position is at least 90% correct across examples. It does not measure the share of entirely correct chains. The step control stops at 5,000 updates. The time control continues that same truncated run to the full-depth training time, within a group of four updates. See the [training budgets](tracking/tables/budgets.csv), [position scores](tracking/tables/all_positions.csv) and [gradient probes](tracking/tables/gradient_checks.csv). Seed 42 informed the choice of the lower rate after all three original outcomes were known.

### Restart at the 32-to-64 transition

~~~sh
(
  set -e
  cd experiments/transition
  python3 prefix.py --history data/history_42.json --out repeat
  python3 audit.py --folder repeat
  python3 branch.py --folder repeat
  python3 report.py --folder repeat
)
~~~

This diagnostic deliberately checks that the seed-42 prefix matches the historical run through update 1,400 before branching. If numerical differences prevent that match, the audit stops. A newly trained state is a different experiment. The six conditions use two learning rates and three backward implementations. See [the trajectories](transition/data/curves.csv) and [the summary](transition/data/summary.csv). The ordinary-autograd branch ran for 200 updates. It is a local control for loss of the earlier skill, with no claim of full-run equivalence.

### WikiText-103 on the Tesla V100

~~~sh
(
  set -e
  cd experiments/language
  python3 prepare_data.py
  cmp receipts/data.json prepared/data.json
  mkdir -p repeat/receipts
  cp receipts/data.json repeat/receipts/
  python3 pilot.py --seed 31415 --out repeat/v100
  python3 score.py --out repeat/v100
  python3 pilot.py --seed 27182 --out repeat/v100b
  python3 score.py --out repeat/v100b
  python3 summarize.py --root repeat --runs v100 v100b --check-weights
)
~~~

The script fetches the pinned public training and validation files and trains the tokenizer locally. If the original public BPE preparation already exists, use the option --existing with --source pointing to that directory. The [token receipt](language/receipts/data.json) identifies the validation offset and both streams by digest. Each update samples eight 128-token contexts with replacement. At each measured depth the model scores the same 131,072 validation targets. The second seed followed inspection of the first. All eight snapshots were frozen before their respective evaluations, without selecting checkpoints on validation scores.

We used a common learning-rate schedule and the same forward rule for the three backward methods. Truncation detaches the two states before the last eight iterations and leaves input injection differentiable. Timed updates include optimization and synchronization. The timings exclude graph setup, evaluation, batch preparation and checkpoint writes. PyTorch peak allocation includes the four resident CUDA graphs. It is not the isolated size of saved activations. See [the learning curves](language/tables/training.csv) and [the gradient probes](language/tables/gradient_probes.csv).
