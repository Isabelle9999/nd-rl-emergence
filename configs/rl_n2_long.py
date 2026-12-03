"""rung n2-long: rl on the theorems that need two nested subproofs and more lines than training
proofs have, from the size m model"""

out_dir = "runs/rl-n2-long"
init = "runs/sft-m/ckpt.pt"
bucket = "n2-long"
# every theorem, for the contract's rl-test minimum
eval_take = 0
