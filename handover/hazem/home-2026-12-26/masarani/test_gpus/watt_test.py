import torch
import time

device = "cuda:3"  # change to cuda:2 if needed

# Shapes from your example
batch = 1024
seq_len = 1024
hidden = 5120
out_dim = 2560

# Random tensors
scan_output = torch.randn(batch, hidden, seq_len, device=device, dtype=torch.float16)
linear = torch.nn.Linear(hidden, out_dim, device=device, dtype=torch.float16)

# Warmup
for _ in range(20):
    x = scan_output.transpose(1,2).contiguous()
    y = linear(x)

torch.cuda.synchronize()

# Benchmark
iters = 100
start = time.time()

for _ in range(iters):
    x = scan_output.transpose(1,2).contiguous()
    y = linear(x)

torch.cuda.synchronize()
end = time.time()

print("Average time per iteration:", (end-start)/iters, "seconds")
print("Output shape:", y.shape)