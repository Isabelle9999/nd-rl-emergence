"""the n3 rung by rejection fine-tuning: the rl rung's prompts, rollouts and budget, the accepted
rollouts as supervised targets"""

out_dir = "runs/rft-n3"
init = "runs/sft-m/ckpt.pt"
bucket = "n3"
# every theorem, for the contract's rl-test minimum
eval_take = 0
mode = "rft"
