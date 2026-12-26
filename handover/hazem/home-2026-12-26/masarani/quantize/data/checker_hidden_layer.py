import os
import pickle
import torch
import csv

def load_hidden_layer(path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["hidden_states"], data["allreduce_latency"]

def calculate_metrics(tensor, latency_us):
    num_elements = tensor.numel()
    bytes_per_element = tensor.element_size()  # automatically 2 for float16, 4 for float32
    traffic_MB = num_elements * bytes_per_element / (1024 ** 2)
    throughput_MBps = traffic_MB / (latency_us / 1e6)
    return traffic_MB, throughput_MBps

def compare_tensors(t16, t32):
    close_4 = torch.isclose(t16, t32, rtol=1e-4)
    ratio_4 = (close_4.sum() / close_4.numel()) * 100
    close_2 = torch.isclose(t16, t32, rtol=1e-2)
    ratio_2 = (close_2.sum() / close_2.numel()) * 100
    abs_diff = torch.mean(torch.abs(t16 - t32)).item()
    rel_diff = torch.mean(torch.abs((t16 - t32) / (t32 + 1e-9))).item()
    return ratio_4.item(), ratio_2.item(), abs_diff, rel_diff

def compare_layers(layer_idx, dir16="output16", dir32="output32"):
    file16 = os.path.join(dir16, f"hidden_layer_{layer_idx:02d}.pkl")
    file32 = os.path.join(dir32, f"hidden_layer_{layer_idx:02d}.pkl")

    t16, lat16 = load_hidden_layer(file16)
    t32, lat32 = load_hidden_layer(file32)

    # Compare tensors
    ratio_4, ratio_2, abs_diff, rel_diff = compare_tensors(t16, t32)

    # Calculate metrics
    t16 = t16.to(torch.float16)
    traffic16, throughput16 = calculate_metrics(t16, lat16)
    traffic32, throughput32 = calculate_metrics(t32, lat32)

    print(f"\n=== Hidden Layer {layer_idx} Comparison ===")
    print(f"Allclose (rtol=1e-4): {ratio_4:.2f}")
    print(f"Allclose (rtol=1e-2): {ratio_2:.2f}")
    print(f"Mean absolute diff: {abs_diff:.6f}")
    print(f"Mean relative diff: {rel_diff:.6f}")
    print(f"Latency 16-bit: {lat16:.3f} µs")
    print(f"Latency 32-bit: {lat32:.3f} µs")
    print(f"Traffic 16-bit: {traffic16:.3f} MB, Throughput: {throughput16:.3f} MB/s")
    print(f"Traffic 32-bit: {traffic32:.3f} MB, Throughput: {throughput32:.3f} MB/s")

    # Return dictionary for saving to CSV
    return {
        "layer_idx": layer_idx,
        "ratio_rtol_1e-4": ratio_4,
        "ratio_rtol_1e-2": ratio_2,
        "abs_diff": abs_diff,
        "rel_diff": rel_diff,
        "latency_16_us": lat16,
        "latency_32_us": lat32,
        "traffic_16_MB": traffic16,
        "throughput_16_MBps": throughput16,
        "traffic_32_MB": traffic32,
        "throughput_32_MBps": throughput32
    }


if __name__ == "__main__":
    results = []
    output_file = "hidden_layers_comp_res.csv"

    # Example: compare layers 1 to 64
    for layer_idx in range(1, 65):
        res = compare_layers(layer_idx)
        results.append(res)

    # Save all results to CSV
    with open(output_file, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✅ Results saved to {output_file}")
