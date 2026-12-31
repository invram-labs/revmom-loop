# Depth and position accuracy on the RTX 4060

Original encoding with no start token. The first two positions have a structural ambiguity on repeated symbols. See S3_PROTOCOL.md.
Training seeds were 42, 777, 2026. Each position is scored across 4,096 sequences. All inference depths for an arm use identical frozen parameters and examples. The final column is the difference in percentage points from the largest training depth.

| Training arm | Operations | 8 loops | 16 | 32 | 64 | 128 | 128 minus 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full depth | 4 | 51.15% | 59.21% | 62.33% | 62.16% | 59.16% | -2.99 |
| Full depth | 8 | 25.07% | 52.47% | 55.62% | 55.97% | 54.83% | -1.13 |
| Full depth | 16 | 17.20% | 25.02% | 46.88% | 46.88% | 45.61% | -1.27 |
| Full depth | 32 | 16.87% | 17.07% | 22.10% | 32.84% | 32.66% | -0.18 |
| Full depth | 64 | 16.41% | 16.85% | 16.54% | 16.51% | 16.89% | +0.37 |
| Full depth | 128 | 16.98% | 16.54% | 16.45% | 16.93% | 16.89% | -0.03 |
| Last 8, equal updates | 4 | 88.37% | 88.15% | 86.42% | 79.88% | 68.86% | -11.03 |
| Last 8, equal updates | 8 | 56.79% | 63.06% | 62.54% | 60.72% | 56.36% | -4.35 |
| Last 8, equal updates | 16 | 16.53% | 39.31% | 41.38% | 40.58% | 38.48% | -2.09 |
| Last 8, equal updates | 32 | 16.93% | 16.05% | 16.59% | 16.77% | 16.96% | +0.19 |
| Last 8, equal updates | 64 | 17.24% | 17.51% | 17.14% | 17.09% | 16.61% | -0.48 |
| Last 8, equal updates | 128 | 16.83% | 17.02% | 16.94% | 16.37% | 16.24% | -0.13 |
| Last 8, equal update time | 4 | 89.42% | 91.59% | 91.60% | 89.25% | 83.59% | -5.66 |
| Last 8, equal update time | 8 | 68.80% | 87.92% | 88.36% | 87.22% | 84.81% | -2.41 |
| Last 8, equal update time | 16 | 15.76% | 61.81% | 71.33% | 71.61% | 70.56% | -1.04 |
| Last 8, equal update time | 32 | 16.76% | 16.74% | 56.65% | 63.58% | 63.28% | -0.30 |
| Last 8, equal update time | 64 | 16.27% | 16.89% | 16.22% | 30.71% | 35.04% | +4.33 |
| Last 8, equal update time | 128 | 16.37% | 16.98% | 16.44% | 17.07% | 17.00% | -0.07 |

## Training-seed variation

Each pair of values gives the result at 64 and 128 inference loops. H90 requires every earlier position to clear the threshold. The farthest individual position that clears 90% may skip errors. It is included as an exploratory diagnostic.

| Seed | Arm | H90 | Farthest at 90% | 16 operations | 32 operations | 64 operations |
|---:|---|---:|---:|---:|---:|---:|
| 42 | Full depth | 0 → 0 | 0 → 0 | 40.04% → 38.21% | 16.99% → 16.50% | 16.72% → 17.19% |
| 42 | Last 8, equal updates | 1 → 0 | 1 → 0 | 17.07% → 16.80% | 16.48% → 17.11% | 17.38% → 16.99% |
| 42 | Last 8, equal update time | 1 → 1 | 1 → 1 | 27.03% → 26.81% | 17.14% → 16.24% | 15.45% → 15.65% |
| 777 | Full depth | 1 → 1 | 1 → 1 | 84.59% → 82.54% | 65.65% → 65.60% | 16.43% → 17.24% |
| 777 | Last 8, equal updates | 1 → 1 | 1 → 1 | 17.07% → 16.67% | 16.55% → 17.11% | 17.41% → 17.26% |
| 777 | Last 8, equal update time | 1 → 1 | 41 → 43 | 95.34% → 92.72% | 92.87% → 92.43% | 60.23% → 73.54% |
| 2026 | Full depth | 1 → 0 | 1 → 0 | 15.99% → 16.06% | 15.87% → 15.87% | 16.38% → 16.24% |
| 2026 | Last 8, equal updates | 0 → 0 | 0 → 0 | 87.60% → 81.98% | 17.29% → 16.65% | 16.48% → 15.58% |
| 2026 | Last 8, equal update time | 1 → 1 | 21 → 20 | 92.46% → 92.16% | 80.74% → 81.18% | 16.46% → 15.94% |

The independent curriculum gates can give the arms different amounts of data. The time comparison counts synchronized training updates only. Validation, test evaluation, data generation, graph setup and writing files are excluded. The shared test bank measures paired changes within a model. Reusing it across seeds does not create additional independent test sets.
