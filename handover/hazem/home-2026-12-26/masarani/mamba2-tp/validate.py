import torch

# Load tensors
dist = torch.load("results/dist_1_32_0_2.pt").to("cuda:0")
orig = torch.load("results/orig_1_32_0.pt").to("cuda:0")

# Make sure they have the same shape
print("dist shape:", dist.shape)
print("orig shape:", orig.shape)

assert dist.shape == orig.shape, "Tensors must have the same shape"

# Convert to float for stable computation
dist_f = dist.float()
orig_f = orig.float()

# Compute RMSE
rmse = torch.sqrt(torch.mean((dist_f - orig_f) ** 2))

print(f"RMSE: {rmse.item():.10f}")

# Threshold check
threshold = 1e-5

# Absolute difference
diff = torch.abs(dist_f - orig_f)

# Count elements outside threshold
num_not_close = torch.sum(diff > threshold).item()

# Total elements
total_elements = diff.numel()

print(f"Elements not within threshold {threshold}: {num_not_close}")
print(f"Total elements: {total_elements}")
print(f"Percentage not close: {100 * num_not_close / total_elements:.6f}%")

