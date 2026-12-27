"""after sft_m.py: the size m model fine-tuned on training rows alone, the steps of an arm over
the rows h2-rl.jsonl has in the card; per seed k of 0, 1 and 2, --seed=k --out_dir=runs/h2/none-k,
each with --ft_peak=<the choice file's peak>, then the next rung, rl_n3.py with
--init=runs/h2/none-k/ckpt.pt --seed=k --out_dir=runs/h2/none-k-n3"""

out_dir = "runs/h2/none"
init = "runs/sft-m/ckpt.pt"
arm = "none"
aug_file = ""
