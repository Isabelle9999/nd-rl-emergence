"""after rl_n2.py: the learning-rate sweep, 256 steps at seed 0, evaluated on the take's rl-train
theorems alone; per rate x of RATES in nd_sandbox/eval/sweep.py, python -m nd_sandbox.rl.grpo
configs/rl_n2.py configs/lr_sweep.py --learning_rate=x --out_dir=runs/sweep/lr-x, then python -m
nd_sandbox.eval.sweep runs/sweep --out=<dir>"""

out_dir = "runs/sweep/lr"
max_steps = 256
eval_split = "rl-train"
