"""rung n3: rl on the theorems that need three nested subproofs, from the size m model"""

out_dir = "runs/rl-n3"
init = "runs/sft-m/ckpt.pt"
bucket = "n3"
# every theorem, for the contract's rl-test minimum
eval_take = 0
