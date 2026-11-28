Fixed numerical random tables / 固定随机数值表
bootstrap_indices.npz contains ALL 100,000 bootstrap index rows for each study.
These are the actual resampling integers, not just seeds.
RUNME verifies their file/value hashes and reads these arrays directly.
The CSV files show only the first 20 rows for convenient inspection.
No new ODE or transfer experiment uses random inputs.
The archived image measurements are fixed data; this package reproduces their statistics, not GPU image generation.
Full tables can be loaded with numpy.load('random_tables/bootstrap_indices.npz', allow_pickle=False).
