"""after sft_m.py: the size m model fine-tuned on the oracle proofs of S at the contract's share
and passes; per seed k of 0, 1 and 2, --seed=k --out_dir=runs/h2/oracle-k, each with
--ft_peak=<the choice file's peak>, then the next rung, rl_n3.py with
--init=runs/h2/oracle-k/ckpt.pt --seed=k --out_dir=runs/h2/oracle-k-n3"""

out_dir = "runs/h2/oracle"
init = "runs/sft-m/ckpt.pt"
arm = "oracle"
aug_file = "h2-oracle.jsonl"
