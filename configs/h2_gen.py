"""after sft_m.py: the size m model fine-tuned on generator proofs at nesting 2, as many as S
gives, at the contract's share and passes; per seed k of 0, 1 and 2, --seed=k
--out_dir=runs/h2/gen-k, each with --ft_peak=<the choice file's peak>, then the next rung,
rl_n3.py with --init=runs/h2/gen-k/ckpt.pt --seed=k --out_dir=runs/h2/gen-k-n3"""

out_dir = "runs/h2/gen"
init = "runs/sft-m/ckpt.pt"
arm = "gen"
aug_file = "h2-gen.jsonl"
