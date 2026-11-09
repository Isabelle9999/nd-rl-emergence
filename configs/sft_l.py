"""size l: 8 layers, 8 heads, 448 wide, the largest under 20m parameters"""

out_dir = "runs/sft-l"
eval_interval = 1000
eval_iters = 200
seed = 0
# data
train_size = 2_000_000
batch_size = 64
gradient_accumulation_steps = 1
# model
n_layer = 8
n_head = 8
n_embd = 448
# adamw
learning_rate = 6e-4
max_iters = 31_250
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
# schedule
warmup_iters = 500
lr_decay_iters = 31_250
min_lr = 6e-5
# system
dtype = "bfloat16"
