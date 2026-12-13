"""the rule-split control by rejection fine-tuning: the rl control's prompts, rollouts and budget,
the accepted rollouts as supervised targets"""

out_dir = "runs/rft-rule"
init = "runs/sft-rule/ckpt.pt"
bucket = "rule"
mix_file = "rule-train.jsonl"
mode = "rft"
