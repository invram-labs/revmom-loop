# Depth and position accuracy on the RTX 4060

Follow-up with an explicit start marker and a new test bank.
Training seeds were 42, 777, 2026. Each position is scored across 4,096 sequences. All inference depths for an arm use identical frozen parameters and examples. The final column is the difference in percentage points from the largest training depth.

| Training arm | Operations | 8 loops | 16 | 32 | 64 | 128 | 128 minus 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full depth | 4 | 19.81% | 19.20% | 19.71% | 19.65% | 19.13% | -0.52 |
| Full depth | 8 | 16.33% | 16.73% | 16.74% | 16.65% | 16.63% | -0.02 |
| Full depth | 16 | 16.99% | 16.83% | 17.13% | 16.98% | 16.83% | -0.15 |
| Full depth | 32 | 15.90% | 15.81% | 15.67% | 15.66% | 15.93% | +0.27 |
| Full depth | 64 | 17.24% | 16.83% | 17.10% | 17.20% | 16.98% | -0.22 |
| Full depth | 128 | 17.20% | 17.17% | 17.20% | 17.11% | 17.00% | -0.11 |
| Last 8, equal updates | 4 | 77.11% | 76.23% | 75.08% | 73.69% | 71.43% | -2.26 |
| Last 8, equal updates | 8 | 72.03% | 72.04% | 71.98% | 71.68% | 70.65% | -1.03 |
| Last 8, equal updates | 16 | 19.53% | 71.45% | 72.51% | 72.13% | 71.13% | -0.99 |
| Last 8, equal updates | 32 | 16.44% | 18.08% | 47.92% | 51.16% | 49.85% | -1.31 |
| Last 8, equal updates | 64 | 16.60% | 16.71% | 16.67% | 16.86% | 22.55% | +5.69 |
| Last 8, equal updates | 128 | 16.99% | 16.56% | 17.05% | 17.21% | 17.03% | -0.18 |
| Last 8, equal update time | 4 | 76.11% | 79.31% | 77.85% | 75.31% | 61.56% | -13.75 |
| Last 8, equal update time | 8 | 62.30% | 74.47% | 75.70% | 74.85% | 64.93% | -9.93 |
| Last 8, equal update time | 16 | 16.63% | 68.60% | 71.34% | 72.59% | 63.40% | -9.19 |
| Last 8, equal update time | 32 | 16.83% | 16.66% | 40.87% | 59.53% | 50.18% | -9.35 |
| Last 8, equal update time | 64 | 16.47% | 16.52% | 16.70% | 16.55% | 19.79% | +3.24 |
| Last 8, equal update time | 128 | 16.32% | 16.45% | 16.18% | 16.54% | 16.29% | -0.24 |

## Training-seed variation

Each pair of values gives the result at 64 and 128 inference loops. H90 requires every earlier position to clear the threshold. The farthest individual position that clears 90% may skip errors. It is included as an exploratory diagnostic.

| Seed | Arm | H90 | Farthest at 90% | 16 operations | 32 operations | 64 operations |
|---:|---|---:|---:|---:|---:|---:|
| 42 | Full depth | 0 → 0 | 0 → 0 | 18.24% → 18.24% | 15.65% → 15.65% | 17.11% → 17.11% |
| 42 | Last 8, equal updates | 23 → 21 | 23 → 21 | 98.51% → 95.53% | 44.36% → 41.97% | 16.72% → 16.50% |
| 42 | Last 8, equal update time | 0 → 0 | 0 → 0 | 21.34% → 20.58% | 17.31% → 17.38% | 16.58% → 16.58% |
| 777 | Full depth | 0 → 0 | 0 → 0 | 16.14% → 16.14% | 16.19% → 16.19% | 16.67% → 16.67% |
| 777 | Last 8, equal updates | 38 → 34 | 38 → 34 | 99.63% → 99.63% | 93.46% → 91.92% | 16.75% → 34.03% |
| 777 | Last 8, equal update time | 29 → 30 | 29 → 30 | 99.78% → 99.73% | 84.79% → 85.38% | 16.60% → 25.73% |
| 2026 | Full depth | 0 → 0 | 0 → 0 | 16.55% → 16.11% | 15.14% → 15.94% | 17.80% → 17.14% |
| 2026 | Last 8, equal updates | 2 → 1 | 2 → 1 | 18.24% → 18.24% | 15.65% → 15.65% | 17.11% → 17.11% |
| 2026 | Last 8, equal update time | 20 → 1 | 20 → 1 | 96.66% → 69.90% | 76.49% → 47.78% | 16.48% → 17.07% |

The independent curriculum gates can give the arms different amounts of data. The time comparison counts synchronized training updates only. Validation, test evaluation, data generation, graph setup and writing files are excluded. The shared test bank measures paired changes within a model. Reusing it across seeds does not create additional independent test sets.
