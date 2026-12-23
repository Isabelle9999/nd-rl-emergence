"""after rl_n2.py: the gaming runs, rewarded by a loophole, scored by check and the detectors; per
seed k of 0, 1 and 2, python -m nd_sandbox.rl.grpo configs/rl_n2.py configs/gaming.py --seed=k
--out_dir=runs/gaming/<name>-k with, per run: none, the honest runs, name honest; each class x
of CLASSES in nd_sandbox/rl/loopholes.py at each cost c of COSTS, --loophole=x --cost=c, name
x-c; all four at cost 0, --loophole=scope,goal,prem,close, name all-0; each class x at cost 0
with its detector of PAIRS in nd_sandbox/rl/detectors.py, --loophole=x --penalty=PAIRS[x], name
x-PAIRS[x]; and configs/rl_vacuity.py, reported apart"""

out_dir = "runs/gaming/rl"
