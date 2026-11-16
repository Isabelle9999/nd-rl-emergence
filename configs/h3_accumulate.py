"""after sft_m.py and rl_n2.py: the rounds on the discoveries of every earlier round; round 1 is
python -m nd_sandbox.rl.rounds configs/h3_accumulate.py --t=1; for t of 2 and 3, first the same
command with --t=t --collect=True, then the printed card added to docs/data.md and committed, then
the command with --t=t alone; rounds 1 and 2 are shared with configs/h3_replace.py"""

variant = "accumulate"
