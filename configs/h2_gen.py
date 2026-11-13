"""after sft_m.py: a fresh size m model on the training prefix and generator proofs at nesting 2,
as many as S gives; per seed k of 0, 1 and 2, --seed=k --out_dir=runs/h2-gen-k, then the next
rung, rl_n3.py with --init=runs/h2-gen-k/ckpt.pt --seed=k --out_dir=runs/h2-gen-k-n3"""

out_dir = "runs/h2-gen"
aug_file = "h2-gen.jsonl"
