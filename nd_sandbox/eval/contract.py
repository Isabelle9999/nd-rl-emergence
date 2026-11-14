"""the pre-registered thresholds, frozen before any model is trained"""

# reach
CONFIDENCE = 0.95
RULE_OF_THREE = 3.0
SAMPLES_PER_CALL = 1
# solved
SOLVED = 0.5
P_SAMPLES = 200
P_TEMPERATURE = 1.0
# compounding
RUNGS_PER_ROUND = 1
ROUNDS = 3
SATURATION = 1.0
# runs
SEEDS = 3
# held-out buckets
RL_TEST_MIN = 200
SMD_MAX = 0.1
# discovery order
ORDER = (("local",), ("IMPI",), ("NEGI", "NEGE"), ("ORE", "IFFI"), ("nested",))
# h2
AUG_SHARE = 0.3
AUG_PASSES = 4
