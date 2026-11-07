"""the pre-registered thresholds, frozen before any model is trained"""

# reach: no accepted proof in n samples bounds p below RULE_OF_THREE / n
CONFIDENCE = 0.95
RULE_OF_THREE = 3.0
# sft samples per rl checker call, so n >= b
SAMPLES_PER_CALL = 1
# p after rl that counts a theorem as solved
SOLVED = 0.5
# compounding: rungs gained per round, for at least this many rounds
RUNGS_PER_ROUND = 1
ROUNDS = 3
# saturation: p on the next rung below SATURATION / b
SATURATION = 1.0
# every condition; results are the fraction of seeds
SEEDS = 3
# held-out buckets
RL_TEST_MIN = 200
SMD_MAX = 0.1
# discovery order, easiest first
ORDER = (("local",), ("IMPI",), ("NEGI", "NEGE"), ("ORE", "IFFI"), ("nested",))
