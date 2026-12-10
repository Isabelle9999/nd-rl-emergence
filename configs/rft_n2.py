"""the n2 rung by rejection fine-tuning: the rl rung's prompts, rollouts and budget, the accepted
rollouts as supervised targets"""

out_dir = "runs/rft-n2"
init = "runs/sft-m/ckpt.pt"
bucket = "n2"
mode = "rft"
