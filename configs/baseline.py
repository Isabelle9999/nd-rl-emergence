"""for the h1 table, after a rung: the supervised model itself, as many samples per theorem as the
rung's budget, on the rung's solved rl-test theorems, those some rl or rft seed of the rung solves
at its last eval, listed from the run files by python -m nd_sandbox.eval.figures <runs dir>
--solved=<bucket> --init=<init path> --keys=<file> and passed as --eval_keys=<file> on the command
line; a rung with none solved takes no baseline. the h3 round driver, nd_sandbox/rl/rounds.py, runs
it before rl instead: each chain's start on every rl-test theorem of the rung, with no keys file"""

max_steps = 0
eval_split = "rl-test"
# 1024 steps of 64 prompts in groups of 16
p_samples = 1_048_576
# about 5 gb of cache at size m
eval_chunk = 1024
