"""the rule-split control: rl on theorems that need NEGE, from a model that never saw it"""

out_dir = "runs/rl-rule"
init = "runs/sft-rule/ckpt.pt"
bucket = "rule"
mix_file = "rule-train.jsonl"
