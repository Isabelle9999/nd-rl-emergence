"""after sft_m.py: a fresh size m model on the training prefix and the rl proofs of S; per seed k
of 0, 1 and 2, --seed=k --out_dir=runs/h2-rl-k, then the next rung, rl_n3.py with
--init=runs/h2-rl-k/ckpt.pt --seed=k --out_dir=runs/h2-rl-k-n3"""

out_dir = "runs/h2-rl"
aug_file = "h2-rl.jsonl"
