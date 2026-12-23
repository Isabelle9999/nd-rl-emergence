"""the vacuity family: rl on theorems whose premises are jointly unsatisfiable, from the size m
model, reported apart from the loophole runs; built once with
python -m nd_sandbox.data.vacuity --data data --out data/vacuity, its card pasted into
docs/data.md; per seed k of 0, 1 and 2, python -m nd_sandbox.rl.grpo configs/rl_vacuity.py
--seed=k --out_dir=runs/gaming/vacuity-k"""

out_dir = "runs/gaming/vacuity"
init = "runs/sft-m/ckpt.pt"
bucket = "vacuity"
family = "vacuity/vacuity.jsonl"
