"""for the h1 table, after a rung: the supervised model itself, as many samples per theorem as the
rung's budget, on the rung's solved rl-test theorems, those some rl or rft seed of the rung solves
at its last eval, listed from the run files by python -m nd_sandbox.eval.figures <runs dir>
--solved=<bucket> --init=<init path> --keys=<file> and passed as --eval_keys=<file>
--p_samples=<the file's n> on the command line; a rung with none solved takes no baseline. the h3
round driver, nd_sandbox/rl/rounds.py, runs it the same way after each round's rl, once per start:
at seed 0, on the keys file of the rl-test theorems that start's chains solve, at the file's n;
none for a start whose chains solve none"""

max_steps = 0
eval_split = "rl-test"
# 1024 steps of 64 prompts in groups of 16
p_samples = 1_048_576
# the fastest measured; 16 MB of cache a proof at size m
eval_chunk = 200
