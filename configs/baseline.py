"""after a rung: the supervised model itself, as many samples per theorem as the rung's budget"""

max_steps = 0
# 1024 steps of 64 prompts in groups of 16
p_samples = 1_048_576
eval_chunk = 4096
