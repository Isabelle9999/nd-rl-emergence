"""after a rung: the supervised model itself, as many samples per theorem as the rung's budget, on
the rung's rl-test theorems"""

max_steps = 0
eval_split = "rl-test"
# 1024 steps of 64 prompts in groups of 16
p_samples = 1_048_576
# about 5 gb of cache at size m
eval_chunk = 1024
