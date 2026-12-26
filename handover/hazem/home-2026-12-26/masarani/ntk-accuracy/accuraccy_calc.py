import torch
import pickle
import matplotlib.pyplot as plt
import json
import os
import sys

# Load files
with open("output16.pkl", "rb") as f:
    out16 = pickle.load(f)

with open("output32.pkl", "rb") as f:
    out32 = pickle.load(f)

with open("tokenizer.pkl", "rb") as f:
    data = pickle.load(f)
    optim = torch.tensor(data["output_ids"])  # or the correct embedding tensor

# Align shapes safely
min_N = min(out16.shape[0], out32.shape[0], optim.shape[0])
min_B = min(out16.shape[1], out32.shape[1], optim.shape[1])
min_seq = min(out16.shape[2], out32.shape[2], optim.shape[2])
min_emb = min(out16.shape[3], out32.shape[3], optim.shape[3])

print(f"Unaligned shapes: out16 {out16.shape}, out32 {out32.shape}, optim {optim.shape}")

out16 = out16[:min_N, :min_B, :min_seq, :min_emb]
out32 = out32[:min_N, :min_B, :min_seq, :min_emb]
optim = optim[:min_N, :min_B, :min_seq, :min_emb]

print(f"Aligned shapes: out16 {out16.shape}, out32 {out32.shape}, optim {optim.shape}")
sys.exit(0)
# Create output directory
os.makedirs("accuracy_results", exist_ok=True)

# Tolerances to test
tolerances = [1e-2, 1e-3, 1e-4, 1e-5]
results = {}

plt.figure(figsize=(10, 5))  # combined plot

for tol in tolerances:
    print(f"\n=== Processing tolerance: {tol} ===")

    # Boolean tensor of elementwise closeness
    equal = torch.isclose(out16, out32, atol=tol)
    equal = equal.float()

    # Compute per-sample and cumulative accuracies
    per_sample_accuracy = equal.view(equal.size(0), -1).mean(dim=1)
    cumulative_accuracy = torch.cumsum(per_sample_accuracy, dim=0) / torch.arange(
        1, len(per_sample_accuracy) + 1, device=per_sample_accuracy.device
    )

    acc_list = cumulative_accuracy.tolist()
    results[str(tol)] = acc_list

    # Add to combined plot
    plt.plot(acc_list, label=f"tol={tol}", linewidth=2)

    # Save JSON for each tolerance
    json_path = f"accuracy_results/accumulated_accuracy_tol{tol}.json"
    with open(json_path, "w") as f:
        json.dump(acc_list, f)

    print(f"Saved JSON: {json_path}")
    print(f"Final cumulative accuracy: {cumulative_accuracy[-1].item() * 100:.4f}%")

# Finalize combined plot
plt.xlabel("Sample Index (1–N)")
plt.ylabel("Cumulative Elementwise Accuracy")
plt.title("Cumulative Accuracy for Different Tolerances")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

combined_image_path = "accuracy_results/accumulated_accuracy_all_tolerances.png"
plt.savefig(combined_image_path, dpi=300)
plt.close()

# Save all results in one combined JSON
with open("accuracy_results/all_tolerances_results.json", "w") as f:
    json.dump(results, f)

print(f"\nAll tolerance runs completed. Combined plot saved at: {combined_image_path}")
