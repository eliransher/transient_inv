# transient_inv

To generate models from underrepresented input groups:

```bash
python code/inventory_simpy_ph.py --partition-counts-csv results_by_test_set.csv --partition-count-threshold 20000 --partition-simulations 5000 --replications 110000 --horizon 100
```

The CSV path is relative to `code/`, or can be absolute. Required columns are
`Test Set,D,L,rho,S,s,num_files`. Only groups numbered 1 through 32 participate;
summary rows are ignored. Use an updated counts CSV for the intended dataset.
The supplied `code/results_by_test_set.csv` contains 357,759 models across 32
groups, with 26 groups below 20,000. The additional `val_SAE` column does not
affect selection. `code/parallel_rgb.sh` uses this file for partition sampling.

Before generating each model, the sampler chooses a group with probability
proportional to `max(20000 - current_count, 0)` (using the configured threshold).
For example, counts of 5,000 and 15,000 give selection odds of 3:1. Counts increase
after a model's inventory, order, and loss files are saved, and sampling stops
early if every eligible group reaches the target.

Partition mode supports `S=5..15` and `S=16..30`; small `s` means `s <= S/2`,
large `s` means `s > S/2`, with `0 <= s < S`. Demand and lead-time SCV groups
split at 5; the inter-demand/lead-time mean ratio groups split at 1.

Count updates are kept in memory by each process. The source CSV is unchanged;
separate MPI workers do not share updates. Refresh the counts CSV between batches.

Run the partition sampler checks with:

```bash
python -m unittest discover -s code -p "test_inventory_partition_sampling.py" -v
```
