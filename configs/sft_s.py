"""size s: 4 layers, 4 heads, 128 wide, for quick runs"""

out_dir = "runs/sft-s"
eval_interval = 1000
eval_iters = 200
seed = 0
# data
train_size = 2_000_000
batch_size = 64
gradient_accumulation_steps = 1
# model
n_layer = 4
n_head = 4
n_embd = 128
# adamw
learning_rate = 1e-3
max_iters = 31_250
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
# schedule
warmup_iters = 500
lr_decay_iters = 31_250
min_lr = 1e-4
# system
dtype = "bfloat16"
