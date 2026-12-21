"""after sft_m.py and the augmentations: the fine-tune peak sweep, the size m model fine-tuned on
the generator arm at the contract's share and passes, its loss on the arm's held-out validation
file recorded beside the validation loss; per peak x of PEAKS in nd_sandbox/eval/sweep.py and seed
k of 0, 1 and 2, python -m nd_sandbox.model.sft configs/sft_m.py configs/ft_sweep.py --ft_peak=x
--seed=k --out_dir=runs/sweep/ft-x-k, then python -m nd_sandbox.eval.sweep runs/sweep --ft
--out=<dir>, whose ft.json is the choice file"""

out_dir = "runs/sweep/ft"
init = "runs/sft-m/ckpt.pt"
arm = "gen"
aug_file = "h2-gen.jsonl"
aug_val_file = "h2-gen-val.jsonl"
