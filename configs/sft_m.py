"""size m: the character-level model, 6 layers, 6 heads, 384 wide"""

out_dir = "runs/sft-m"
eval_interval = 1000
eval_iters = 200
seed = 0
# data
train_size = 2_000_000
batch_size = 64
gradient_accumulation_steps = 1
# model
n_layer = 6
n_head = 6
n_embd = 384
# adamw
learning_rate = 1e-3
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
# schedule
warmup_iters = 500
min_lr = 1e-4
# stopping
patience = 5
max_epochs = 10
# system
dtype = "bfloat16"
