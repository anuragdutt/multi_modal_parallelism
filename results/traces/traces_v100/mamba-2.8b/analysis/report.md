# Decode kernel traces: state-spaces/mamba-2.8b-hf (traces_v100)

Per rank, decode steps of the profiled iteration (first 2 skipped). `busy` = union of kernel/memcpy/memset time per step, `span` = first launch to last completion, `gap` = span - busy (GPU idle inside the step: launch overhead or waiting on the peer). Collective kernels include the time they spin waiting for the other rank, so a large `collective` share on one role means that role is the one waiting.
## layout comparison, mean per decode step (us)

B=1, graph:

| layout | rank | busy_us | span_us | gap_us | kernels | collective_us |
|---|---|---|---|---|---|---|
| split2p2rot | 0 | 6,148.1 | 6,460.1 | 312.0 | 597 | 1,761.2 |
| split2p2rot | 1 | 6,139.1 | 6,460.0 | 320.9 | 597 | 1,778.3 |
| split2p2rot | 2 | 6,136.8 | 6,460.0 | 323.2 | 597 | 1,764.8 |
| split2p2rot | 3 | 6,137.1 | 6,460.1 | 323.0 | 597 | 1,767.2 |
| tp4 | 0 | 5,587.7 | 6,101.5 | 513.8 | 725 | 926.2 |
| tp4 | 1 | 5,489.2 | 6,101.2 | 612.0 | 725 | 792.9 |
| tp4 | 2 | 5,472.7 | 6,101.2 | 628.5 | 725 | 766.5 |
| tp4 | 3 | 5,529.6 | 6,101.3 | 571.7 | 725 | 827.4 |

B=8, eager:

| layout | rank | busy_us | span_us | gap_us | kernels | collective_us |
|---|---|---|---|---|---|---|
| split2p2rot | 0 | 97,790.4 | 98,519.5 | 729.1 | 729 | 92,693.6 |
| split2p2rot | 1 | 6,250.1 | 98,226.2 | 91,976.2 | 729 | 1,177.4 |
| split2p2rot | 2 | 97,777.2 | 98,519.5 | 742.3 | 729 | 92,681.8 |
| split2p2rot | 3 | 97,779.6 | 98,519.5 | 739.9 | 729 | 92,681.7 |
| tp4 | 0 | 134,145.8 | 135,065.7 | 919.8 | 793 | 128,684.9 |
| tp4 | 1 | 28,691.0 | 134,809.6 | 106,118.6 | 793 | 23,264.4 |
| tp4 | 2 | 130,252.0 | 135,068.4 | 4,816.4 | 793 | 124,800.0 |
| tp4 | 3 | 115,598.7 | 135,006.8 | 19,408.1 | 793 | 110,139.1 |

B=8, graph:

| layout | rank | busy_us | span_us | gap_us | kernels | collective_us |
|---|---|---|---|---|---|---|
| split2p2rot | 0 | 8,121.6 | 8,510.5 | 388.9 | 727 | 2,444.4 |
| split2p2rot | 1 | 8,112.4 | 8,510.5 | 398.1 | 727 | 2,439.3 |
| split2p2rot | 2 | 7,811.2 | 8,510.5 | 699.4 | 727 | 2,143.0 |
| split2p2rot | 3 | 8,113.3 | 8,510.5 | 397.2 | 727 | 2,445.0 |
| tp4 | 0 | 7,560.8 | 8,122.8 | 562.1 | 791 | 853.0 |
| tp4 | 1 | 7,683.6 | 8,135.9 | 452.3 | 791 | 989.2 |
| tp4 | 2 | 7,681.0 | 8,136.0 | 455.0 | 791 | 962.0 |
| tp4 | 3 | 7,674.9 | 8,135.8 | 460.9 | 791 | 982.9 |

B=64, graph:

| layout | rank | busy_us | span_us | gap_us | kernels | collective_us |
|---|---|---|---|---|---|---|
| split2p2rot | 0 | 12,775.5 | 13,094.4 | 318.9 | 598 | 4,459.8 |
| split2p2rot | 1 | 12,768.0 | 13,094.4 | 326.4 | 598 | 4,434.5 |
| split2p2rot | 2 | 12,755.1 | 13,094.5 | 339.4 | 598 | 4,401.7 |
| split2p2rot | 3 | 12,770.1 | 13,094.5 | 324.3 | 598 | 4,420.4 |
| tp4 | 0 | 9,976.7 | 10,406.2 | 429.5 | 726 | 1,898.9 |
| tp4 | 1 | 9,973.2 | 10,406.3 | 433.1 | 726 | 1,934.4 |
| tp4 | 2 | 9,975.7 | 10,406.2 | 430.5 | 726 | 1,896.4 |
| tp4 | 3 | 9,974.3 | 10,406.0 | 431.7 | 726 | 1,941.5 |



## split2p2rot B=1 graph

trace `results/traces/traces_v100/mamba-2.8b/split2p2rot/b1_graph/trace.sqlite`; nsys run 123.6 s; 29 decode steps analysed; 100% of GPU ops matched to a launch record, the rest attributed by GPU order (graph nodes).

### per rank, mean per decode step

| rank | steps | busy_us | span_us | gap_us | kernels | collective_us | graph_kernels |
|---|---|---|---|---|---|---|---|
| 0.0 | 29 | 6,148.1 | 6,460.1 | 312.0 | 597 | 1,761.2 | 579 |
| 1.0 | 29 | 6,139.1 | 6,460.0 | 320.9 | 597 | 1,778.3 | 579 |
| 2.0 | 29 | 6,136.8 | 6,460.0 | 323.2 | 597 | 1,764.8 | 579 |
| 3.0 | 29 | 6,137.1 | 6,460.1 | 323.0 | 597 | 1,767.2 | 579 |

### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step

rank 0:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 225.0 | 3,353.1 | 0.545 |
| collective | 162.0 | 1,761.2 | 0.286 |
| elementwise | 80.0 | 504.7 | 0.082 |
| norm | 65.0 | 229.4 | 0.037 |
| ssm | 32.0 | 133.7 | 0.022 |
| conv | 32.0 | 117.0 | 0.019 |
| memcpy | 12.0 | 26.8 | 0.004 |
| other | 1.0 | 24.6 | 0.004 |

rank 2:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 225.0 | 3,359.9 | 0.547 |
| collective | 162.0 | 1,764.8 | 0.287 |
| elementwise | 80.0 | 497.7 | 0.081 |
| norm | 65.0 | 230.8 | 0.038 |
| conv | 32.0 | 117.4 | 0.019 |
| ssm | 32.0 | 117.1 | 0.019 |
| memcpy | 12.0 | 26.9 | 0.004 |
| other | 1.0 | 24.6 | 0.004 |

### top 20 kernels, rank 0, per decode step

| short | cls | launches_per_step | us_per_step | mean_us | share |
|---|---|---|---|---|---|
| gemv2T_kernel_val | gemm | 192.0 | 3,115.2 | 16.2 | 0.506 |
| cross_device_reduce_1stage | collective | 161.0 | 1,742.5 | 10.8 | 0.283 |
| unrolled_elementwise_kernel | elementwise | 38.0 | 280.1 | 7.4 | 0.046 |
| triton_red_fused_fused_add_rms_norm_0 | norm | 64.0 | 226.4 | 3.5 | 0.037 |
| vectorized_elementwise_kernel | elementwise | 36.0 | 182.7 | 5.1 | 0.030 |
| _selective_scan_update_kernel | ssm | 32.0 | 133.7 | 4.2 | 0.022 |
| splitKreduce_kernel | gemm | 32.0 | 133.5 | 4.2 | 0.022 |
| _causal_conv1d_update_kernel | conv | 32.0 | 117.0 | 3.7 | 0.019 |
| Kernel2 | gemm | 1.0 | 104.3 | 104.3 | 0.017 |
| memcpy | memcpy | 12.0 | 26.8 | 2.2 | 0.004 |
| cunn_SoftMaxForward | other | 1.0 | 24.6 | 24.6 | 0.004 |
| ncclDevKernel_AllGather_RING_LL | collective | 1.0 | 18.8 | 18.8 | 0.003 |
| reduce_kernel | elementwise | 1.0 | 18.4 | 18.4 | 0.003 |
| index_elementwise_kernel | elementwise | 2.0 | 13.1 | 6.6 | 0.002 |
| distribution_elementwise_grid_stride_kernel | elementwise | 1.0 | 4.4 | 4.4 | 0.001 |
| elementwise_kernel | elementwise | 1.0 | 3.3 | 3.3 | 0.001 |
| triton_red_fused_rms_norm_1 | norm | 1.0 | 3.0 | 3.0 | 0.000 |
| triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | elementwise | 1.0 | 2.6 | 2.6 | 0.000 |

### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation

| rank | parity | segments_per_step | span_us | busy_us | non_collective_us | collective_us | n_collectives | n_ops | gemm_us | ssm_conv_us |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 32 | 97.6 | 92.8 | 78.9 | 13.9 | 3.0 | 12 | 59.4 | 7.8 |
| 0.0 | 1.0 | 31 | 93.3 | 91.1 | 50.9 | 40.2 | 2.0 | 6 | 42.0 | 0.0 |
| 2.0 | 0.0 | 32 | 93.3 | 91.2 | 51.0 | 40.2 | 2.0 | 6 | 42.0 | 0.0 |
| 2.0 | 1.0 | 31 | 97.5 | 92.4 | 78.4 | 14.1 | 3.0 | 12 | 59.6 | 7.3 |

### fusion candidates (runs of small memory-bound ops), rank 0

| signature | before | after | n_ops | runs_per_step | us_per_step |
|---|---|---|---|---|---|
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | cunn_SoftMaxForward | cross_device_reduce_1stage | 24 | 1.0 | 77.1 |
| triton_red_fused_fused_add_rms_norm_0 > unrolled_elementwise_kernel > index_elementwise_kernel | cross_device_reduce_1stage | Kernel2 | 3 | 1.0 | 18.0 |
| unrolled_elementwise_kernel > elementwise_kernel | (step start) | cunn_SoftMaxForward | 2 | 1.0 | 9.6 |

### modules (eager trace), rank 0, per decode step

| path | launches_per_step | us_per_step |
|---|---|---|
| execute_context_0(0)_generation_1(1) | 600.0 | 6,064.6 |
| ncclAllGather | 1.0 | 18.8 |

## split2p2rot B=64 graph

trace `results/traces/traces_v100/mamba-2.8b/split2p2rot/b64_graph/trace.sqlite`; nsys run 103.1 s; 29 decode steps analysed; 100% of GPU ops matched to a launch record, the rest attributed by GPU order (graph nodes).

### per rank, mean per decode step

| rank | steps | busy_us | span_us | gap_us | kernels | collective_us | graph_kernels |
|---|---|---|---|---|---|---|---|
| 0.0 | 29 | 12,775.5 | 13,094.4 | 318.9 | 598 | 4,459.8 | 579 |
| 1.0 | 29 | 12,768.0 | 13,094.4 | 326.4 | 598 | 4,434.5 | 579 |
| 2.0 | 29 | 12,755.1 | 13,094.5 | 339.4 | 598 | 4,401.7 | 579 |
| 3.0 | 29 | 12,770.1 | 13,094.5 | 324.3 | 598 | 4,420.4 | 579 |

### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step

rank 0:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 225.0 | 6,496.6 | 0.508 |
| collective | 162.0 | 4,459.8 | 0.349 |
| elementwise | 81.3 | 629.4 | 0.049 |
| ssm | 32.0 | 625.9 | 0.049 |
| norm | 65.0 | 273.5 | 0.021 |
| conv | 32.0 | 195.6 | 0.015 |
| other | 1.0 | 69.6 | 0.005 |
| memcpy | 12.1 | 27.5 | 0.002 |

rank 2:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 225.0 | 6,532.3 | 0.512 |
| collective | 162.0 | 4,401.7 | 0.345 |
| elementwise | 81.3 | 629.2 | 0.049 |
| ssm | 32.0 | 625.9 | 0.049 |
| norm | 65.0 | 276.2 | 0.022 |
| conv | 32.0 | 194.4 | 0.015 |
| other | 1.0 | 70.4 | 0.006 |
| memcpy | 12.1 | 27.6 | 0.002 |

### top 20 kernels, rank 0, per decode step

| short | cls | launches_per_step | us_per_step | mean_us | share |
|---|---|---|---|---|---|
| Kernel2 | gemm | 193.0 | 6,363.8 | 33.0 | 0.498 |
| cross_device_reduce_1stage | collective | 161.0 | 4,360.9 | 27.1 | 0.341 |
| _selective_scan_update_kernel | ssm | 32.0 | 625.9 | 19.6 | 0.049 |
| unrolled_elementwise_kernel | elementwise | 36.1 | 271.9 | 7.5 | 0.021 |
| triton_red_fused_fused_add_rms_norm_0 | norm | 64.0 | 269.8 | 4.2 | 0.021 |
| vectorized_elementwise_kernel | elementwise | 37.1 | 196.4 | 5.3 | 0.015 |
| _causal_conv1d_update_kernel | conv | 32.0 | 195.6 | 6.1 | 0.015 |
| splitKreduce_kernel | gemm | 32.0 | 132.8 | 4.1 | 0.010 |
| elementwise_kernel | elementwise | 3.0 | 98.9 | 33.0 | 0.008 |
| ncclDevKernel_AllGather_RING_LL | collective | 1.0 | 98.9 | 98.9 | 0.008 |
| cunn_SoftMaxForward | other | 1.0 | 69.6 | 69.6 | 0.005 |
| reduce_kernel | elementwise | 1.0 | 33.3 | 33.3 | 0.003 |
| memcpy | memcpy | 12.1 | 27.5 | 2.3 | 0.002 |
| distribution_elementwise_grid_stride_kernel | elementwise | 1.0 | 19.1 | 19.1 | 0.001 |
| triton_red_fused_rms_norm_1 | norm | 1.0 | 3.7 | 3.7 | 0.000 |
| index_elementwise_kernel | elementwise | 1.1 | 3.7 | 3.4 | 0.000 |
| triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | elementwise | 1.0 | 3.3 | 3.3 | 0.000 |
| vectorized_gather_kernel | elementwise | 1.0 | 2.6 | 2.6 | 0.000 |
| _scatter_gather_elementwise_kernel | elementwise | 0.1 | 0.2 | 2.6 | 0.000 |

### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation

| rank | parity | segments_per_step | span_us | busy_us | non_collective_us | collective_us | n_collectives | n_ops | gemm_us | ssm_conv_us |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 32 | 199.1 | 194.1 | 147.0 | 47.1 | 3.0 | 12 | 109.1 | 25.7 |
| 0.0 | 1.0 | 31 | 187.7 | 185.6 | 97.4 | 88.2 | 2.0 | 6 | 88.9 | 0.0 |
| 2.0 | 0.0 | 32 | 195.7 | 193.4 | 98.2 | 95.1 | 2.0 | 6 | 89.8 | 0.0 |
| 2.0 | 1.0 | 31 | 191.0 | 185.7 | 147.4 | 38.3 | 3.0 | 12 | 109.4 | 25.7 |

### fusion candidates (runs of small memory-bound ops), rank 0

| signature | before | after | n_ops | runs_per_step | us_per_step |
|---|---|---|---|---|---|
| reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | vectorized_elementwise_kernel | cross_device_reduce_1stage | 22 | 0.9 | 78.9 |
| elementwise_kernel > elementwise_kernel | (step start) | cunn_SoftMaxForward | 2 | 1.0 | 72.8 |
| triton_red_fused_fused_add_rms_norm_0 > unrolled_elementwise_kernel > vectorized_gather_kernel | cross_device_reduce_1stage | Kernel2 | 3 | 1.0 | 12.8 |
| reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > index_elementwise_kernel > _scatter_gather_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | vectorized_elementwise_kernel | cross_device_reduce_1stage | 29 | 0.0 | 3.5 |
| reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > memcpy > index_elementwise_kernel > _scatter_gather_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | vectorized_elementwise_kernel | cross_device_reduce_1stage | 29 | 0.0 | 3.5 |

### modules (eager trace), rank 0, per decode step

| path | launches_per_step | us_per_step |
|---|---|---|
| execute_context_0(0)_generation_64(64) | 559.6 | 11,569.6 |
| execute_context_0(0)_generation_63(63) | 21.0 | 428.5 |
| execute_context_0(0)_generation_62(62) | 21.0 | 428.0 |
| ncclAllGather | 1.0 | 98.9 |

## split2p2rot B=8 eager

trace `results/traces/traces_v100/mamba-2.8b/split2p2rot/b8_eager/trace.sqlite`; nsys run 92.7 s; 29 decode steps analysed; 100% of GPU ops matched to a launch record, the rest attributed by GPU order (graph nodes).

### per rank, mean per decode step

| rank | steps | busy_us | span_us | gap_us | kernels | collective_us | graph_kernels |
|---|---|---|---|---|---|---|---|
| 0.0 | 29 | 97,790.4 | 98,519.5 | 729.1 | 729 | 92,693.6 | 0 |
| 1.0 | 29 | 6,250.1 | 98,226.2 | 91,976.2 | 729 | 1,177.4 | 0 |
| 2.0 | 29 | 97,777.2 | 98,519.5 | 742.3 | 729 | 92,681.8 | 0 |
| 3.0 | 29 | 97,779.6 | 98,519.5 | 739.9 | 729 | 92,681.7 | 0 |

### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step

rank 0:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| collective | 162.0 | 92,693.6 | 0.948 |
| gemm | 354.0 | 4,115.5 | 0.042 |
| elementwise | 83.1 | 278.6 | 0.003 |
| memcpy | 172.1 | 251.0 | 0.003 |
| norm | 65.0 | 197.9 | 0.002 |
| ssm | 32.0 | 133.4 | 0.001 |
| conv | 32.0 | 98.5 | 0.001 |
| other | 1.0 | 24.3 | 0.000 |

rank 2:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| collective | 162.0 | 92,681.8 | 0.948 |
| gemm | 354.0 | 4,105.7 | 0.042 |
| elementwise | 83.1 | 292.2 | 0.003 |
| memcpy | 172.1 | 251.3 | 0.003 |
| norm | 65.0 | 192.4 | 0.002 |
| ssm | 32.0 | 133.3 | 0.001 |
| conv | 32.0 | 98.6 | 0.001 |
| other | 1.0 | 24.2 | 0.000 |

### top 20 kernels, rank 0, per decode step

| short | cls | launches_per_step | us_per_step | mean_us | share |
|---|---|---|---|---|---|
| cross_device_reduce_1stage | collective | 161.0 | 92,100.2 | 572.1 | 0.942 |
| Kernel2 | gemm | 193.0 | 3,729.8 | 19.3 | 0.038 |
| ncclDevKernel_AllGather_RING_LL | collective | 1.0 | 593.4 | 593.4 | 0.006 |
| splitKreduce_kernel | gemm | 161.0 | 385.7 | 2.4 | 0.004 |
| memcpy | memcpy | 172.1 | 251.0 | 1.5 | 0.003 |
| fused_add_rms_norm_kernel | norm | 64.0 | 194.5 | 3.0 | 0.002 |
| _selective_scan_update_kernel | ssm | 32.0 | 133.4 | 4.2 | 0.001 |
| unrolled_elementwise_kernel | elementwise | 36.0 | 128.2 | 3.6 | 0.001 |
| _causal_conv1d_update_kernel | conv | 32.0 | 98.5 | 3.1 | 0.001 |
| vectorized_elementwise_kernel | elementwise | 37.0 | 87.2 | 2.4 | 0.001 |
| cunn_SoftMaxForward | other | 1.0 | 24.3 | 24.3 | 0.000 |
| elementwise_kernel | elementwise | 4.0 | 24.3 | 6.1 | 0.000 |
| reduce_kernel | elementwise | 1.0 | 17.8 | 17.8 | 0.000 |
| distribution_elementwise_grid_stride_kernel | elementwise | 1.0 | 7.2 | 7.2 | 0.000 |
| indexSelectSmallIndex | elementwise | 1.0 | 6.3 | 6.3 | 0.000 |
| index_elementwise_kernel | elementwise | 1.1 | 3.7 | 3.5 | 0.000 |
| rms_norm_kernel | norm | 1.0 | 3.4 | 3.4 | 0.000 |
| vectorized_gather_kernel | elementwise | 1.0 | 2.1 | 2.1 | 0.000 |
| triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0 | elementwise | 1.0 | 1.6 | 1.6 | 0.000 |
| _scatter_gather_elementwise_kernel | elementwise | 0.1 | 0.2 | 2.7 | 0.000 |

### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation

| rank | parity | segments_per_step | span_us | busy_us | non_collective_us | collective_us | n_collectives | n_ops | gemm_us | ssm_conv_us |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 32 | 915.9 | 908.9 | 62.9 | 846.0 | 2.0 | 10 | 54.6 | 0.0 |
| 0.0 | 1.0 | 32 | 2,023.6 | 2,011.2 | 88.5 | 1,922.8 | 3.0 | 17 | 70.5 | 7.2 |
| 2.0 | 0.0 | 32 | 926.8 | 914.2 | 88.9 | 825.3 | 3.0 | 17 | 70.8 | 7.2 |
| 2.0 | 1.0 | 32 | 2,005.1 | 1,998.0 | 62.5 | 1,935.4 | 2.0 | 10 | 54.0 | 0.0 |

### fusion candidates (runs of small memory-bound ops), rank 0

| signature | before | after | n_ops | runs_per_step | us_per_step |
|---|---|---|---|---|---|
| vectorized_elementwise_kernel > memcpy | splitKreduce_kernel | cross_device_reduce_1stage | 2 | 32.0 | 113.8 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0 > indexSelectSmallIndex > elementwise_kernel > memcpy | cunn_SoftMaxForward | cross_device_reduce_1stage | 26 | 0.9 | 82.9 |
| elementwise_kernel > elementwise_kernel | (step start) | cunn_SoftMaxForward | 2 | 1.0 | 14.9 |
| fused_add_rms_norm_kernel > unrolled_elementwise_kernel > vectorized_gather_kernel | cross_device_reduce_1stage | Kernel2 | 3 | 1.0 | 8.0 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > memcpy > index_elementwise_kernel > _scatter_gather_elementwise_kernel > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0 > indexSelectSmallIndex > elementwise_kernel > memcpy | cunn_SoftMaxForward | cross_device_reduce_1stage | 30 | 0.0 | 3.5 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > index_elementwise_kernel > _scatter_gather_elementwise_kernel > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0 > indexSelectSmallIndex > elementwise_kernel > memcpy | cunn_SoftMaxForward | cross_device_reduce_1stage | 30 | 0.0 | 3.4 |

### modules (eager trace), rank 0, per decode step

| path | launches_per_step | us_per_step |
|---|---|---|
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | 268.1 | 57,704.6 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'Inputs': [[8, 2560], [8, 2560]]} | 149.0 | 25,346.7 |
| {'Module': 'MambaForCausalLM.backbone.embeddings', 'TrainableParams': {'weight': [12576, 2560]}, 'Inputs': [[8]]} | 4.7 | 3,244.2 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[7, 2560], [7, 2560]]} | 9.9 | 2,165.2 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[6, 2560], [6, 2560]]} | 9.9 | 2,139.6 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.out_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | 119.2 | 1,707.1 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | 119.2 | 1,626.3 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'Inputs': [[7, 2560], [7, 2560]]} | 5.5 | 952.4 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'Inputs': [[6, 2560], [6, 2560]]} | 5.5 | 937.0 |
| ncclAllGather | 1.0 | 593.4 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.x_proj', 'TrainableParams': {'weight': [192, 2560]}, 'Inputs': [[8, 2560]]} | 59.6 | 257.5 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.norm', 'TrainableParams': {'weight': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | 58.7 | 178.2 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.dt_proj', 'TrainableParams': {'weight': [2560, 160], 'bias': [2560]}, 'Inputs': [[8, 160]]} | 29.8 | 142.0 |
| {'Module': 'MambaForCausalLM.backbone.embeddings', 'TrainableParams': {'weight': [12576, 2560]}, 'Inputs': [[7]]} | 0.2 | 140.6 |
| {'Module': 'MambaForCausalLM.backbone.embeddings', 'TrainableParams': {'weight': [12576, 2560]}, 'Inputs': [[6]]} | 0.2 | 129.4 |
| {'Module': 'MambaForCausalLM.logits_processor', 'Inputs': [[8, 2560]]} | 2.8 | 109.4 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.out_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[7, 2560]]} | 4.4 | 62.0 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.out_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[6, 2560]]} | 4.4 | 61.2 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[7, 2560]]} | 4.4 | 59.3 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[6, 2560]]} | 4.4 | 58.8 |

### one layer, kernels in order (eager trace)

| module | short | cls | dur_us | gridX | blockX | registersPerThread |
|---|---|---|---|---|---|---|
| {'Module': 'MambaForCausalLM.backbone.layers.1.norm', 'TrainableParams': {'weight': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | fused_add_rms_norm_kernel | norm | 3.4 | 8 | 1024 | 23 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | Kernel2 | gemm | 24.7 | 8 | 128 | 96 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | splitKreduce_kernel | gemm | 2.4 | 80 | 32 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | _causal_conv1d_update_kernel | conv | 3.4 | 8 | 128 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer.x_proj', 'TrainableParams': {'weight': [192, 2560]}, 'Inputs': [[8, 2560]]} | Kernel2 | gemm | 9.4 | 8 | 128 | 96 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer.x_proj', 'TrainableParams': {'weight': [192, 2560]}, 'Inputs': [[8, 2560]]} | splitKreduce_kernel | gemm | 3.3 | 6 | 32 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | memcpy | memcpy | 1.2 | - | - | - |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | cross_device_reduce_1stage | collective | 959.9 | 1 | 512 | 30 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer.dt_proj', 'TrainableParams': {'weight': [2560, 160], 'bias': [2560]}, 'Inputs': [[8, 160]]} | Kernel2 | gemm | 4.7 | 8 | 128 | 96 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | unrolled_elementwise_kernel | elementwise | 6.8 | 5 | 128 | 29 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | _selective_scan_update_kernel | ssm | 4.7 | 80 | 128 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | memcpy | memcpy | 1.2 | - | - | - |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | cross_device_reduce_1stage | collective | 7.4 | 5 | 512 | 30 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer.out_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | Kernel2 | gemm | 27.7 | 8 | 128 | 96 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer.out_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | splitKreduce_kernel | gemm | 2.8 | 80 | 32 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | memcpy | memcpy | 1.9 | - | - | - |
| {'Module': 'MambaForCausalLM.backbone.layers.1.mixer', 'TrainableParams': {'A': [2560, 16], 'D': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | cross_device_reduce_1stage | collective | 936.0 | 5 | 512 | 30 |

## split2p2rot B=8 graph

trace `results/traces/traces_v100/mamba-2.8b/split2p2rot/b8_graph/trace.sqlite`; nsys run 100.6 s; 31 decode steps analysed; 100% of GPU ops matched to a launch record, the rest attributed by GPU order (graph nodes).

### per rank, mean per decode step

| rank | steps | busy_us | span_us | gap_us | kernels | collective_us | graph_kernels |
|---|---|---|---|---|---|---|---|
| 0.0 | 31 | 8,121.6 | 8,510.5 | 388.9 | 727 | 2,444.4 | 707 |
| 1.0 | 31 | 8,112.4 | 8,510.5 | 398.1 | 727 | 2,439.3 | 707 |
| 2.0 | 31 | 7,811.2 | 8,510.5 | 699.4 | 727 | 2,143.0 | 707 |
| 3.0 | 31 | 8,113.3 | 8,510.5 | 397.2 | 727 | 2,445.0 | 707 |

### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step

rank 0:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 354.0 | 4,631.7 | 0.569 |
| collective | 162.0 | 2,453.8 | 0.302 |
| elementwise | 81.3 | 467.3 | 0.057 |
| norm | 65.0 | 235.0 | 0.029 |
| ssm | 32.0 | 174.5 | 0.021 |
| conv | 32.0 | 120.7 | 0.015 |
| memcpy | 12.1 | 26.6 | 0.003 |
| other | 1.0 | 24.3 | 0.003 |

rank 2:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 354.0 | 4,617.9 | 0.591 |
| collective | 162.0 | 2,143.7 | 0.274 |
| elementwise | 81.3 | 471.1 | 0.060 |
| norm | 65.0 | 234.3 | 0.030 |
| ssm | 32.0 | 175.1 | 0.022 |
| conv | 32.0 | 120.4 | 0.015 |
| memcpy | 12.1 | 26.3 | 0.003 |
| other | 1.0 | 24.4 | 0.003 |

### top 20 kernels, rank 0, per decode step

| short | cls | launches_per_step | us_per_step | mean_us | share |
|---|---|---|---|---|---|
| Kernel2 | gemm | 193.0 | 4,091.9 | 21.2 | 0.503 |
| cross_device_reduce_1stage | collective | 161.0 | 2,415.6 | 15.0 | 0.297 |
| splitKreduce_kernel | gemm | 161.0 | 539.8 | 3.4 | 0.066 |
| unrolled_elementwise_kernel | elementwise | 36.3 | 270.8 | 7.5 | 0.033 |
| triton_red_fused_fused_add_rms_norm_0 | norm | 64.0 | 232.0 | 3.6 | 0.029 |
| _selective_scan_update_kernel | ssm | 32.0 | 174.5 | 5.5 | 0.021 |
| vectorized_elementwise_kernel | elementwise | 36.9 | 140.0 | 3.8 | 0.017 |
| _causal_conv1d_update_kernel | conv | 32.0 | 120.7 | 3.8 | 0.015 |
| ncclDevKernel_AllGather_RING_LL | collective | 1.0 | 38.2 | 38.2 | 0.005 |
| memcpy | memcpy | 12.1 | 26.6 | 2.2 | 0.003 |
| cunn_SoftMaxForward | other | 1.0 | 24.3 | 24.3 | 0.003 |
| elementwise_kernel | elementwise | 3.0 | 22.2 | 7.4 | 0.003 |
| reduce_kernel | elementwise | 1.0 | 18.0 | 18.0 | 0.002 |
| distribution_elementwise_grid_stride_kernel | elementwise | 1.0 | 7.5 | 7.5 | 0.001 |
| index_elementwise_kernel | elementwise | 1.0 | 3.6 | 3.5 | 0.000 |
| triton_red_fused_rms_norm_1 | norm | 1.0 | 3.0 | 3.0 | 0.000 |
| triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | elementwise | 1.0 | 2.7 | 2.7 | 0.000 |
| vectorized_gather_kernel | elementwise | 1.0 | 2.4 | 2.4 | 0.000 |
| _scatter_gather_elementwise_kernel | elementwise | 0.0 | 0.1 | 2.6 | 0.000 |

### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation

| rank | parity | segments_per_step | span_us | busy_us | non_collective_us | collective_us | n_collectives | n_ops | gemm_us | ssm_conv_us |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 32 | 126.8 | 120.8 | 103.2 | 17.6 | 3.0 | 14 | 82.3 | 9.2 |
| 0.0 | 1.0 | 31 | 120.0 | 116.8 | 66.4 | 50.4 | 2.0 | 8 | 58.8 | 0.0 |
| 2.0 | 0.0 | 32 | 118.0 | 114.5 | 65.8 | 48.7 | 2.0 | 8 | 58.3 | 0.0 |
| 2.0 | 1.0 | 31 | 128.8 | 120.0 | 103.3 | 16.7 | 3.0 | 14 | 82.3 | 9.2 |

### fusion candidates (runs of small memory-bound ops), rank 0

| signature | before | after | n_ops | runs_per_step | us_per_step |
|---|---|---|---|---|---|
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | cunn_SoftMaxForward | cross_device_reduce_1stage | 24 | 0.9 | 75.0 |
| elementwise_kernel > elementwise_kernel | (step start) | cunn_SoftMaxForward | 2 | 1.0 | 16.2 |
| triton_red_fused_fused_add_rms_norm_0 > unrolled_elementwise_kernel > vectorized_gather_kernel | cross_device_reduce_1stage | Kernel2 | 3 | 1.0 | 11.5 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > memcpy > index_elementwise_kernel > _scatter_gather_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | cunn_SoftMaxForward | cross_device_reduce_1stage | 31 | 0.0 | 3.2 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | cunn_SoftMaxForward | cross_device_reduce_1stage | 27 | 0.0 | 2.8 |

### modules (eager trace), rank 0, per decode step

| path | launches_per_step | us_per_step |
|---|---|---|
| execute_context_0(0)_generation_8(8) | 681.3 | 7,504.2 |
| execute_context_0(0)_generation_7(7) | 49.0 | 514.3 |
| ncclAllGather | 1.0 | 38.2 |

## tp4 B=1 graph

trace `results/traces/traces_v100/mamba-2.8b/tp4/b1_graph/trace.sqlite`; nsys run 132.2 s; 29 decode steps analysed; 100% of GPU ops matched to a launch record, the rest attributed by GPU order (graph nodes).

### per rank, mean per decode step

| rank | steps | busy_us | span_us | gap_us | kernels | collective_us | graph_kernels |
|---|---|---|---|---|---|---|---|
| 0.0 | 29 | 5,587.7 | 6,101.5 | 513.8 | 725 | 926.2 | 707 |
| 1.0 | 29 | 5,489.2 | 6,101.2 | 612.0 | 725 | 792.9 | 707 |
| 2.0 | 29 | 5,472.7 | 6,101.2 | 628.5 | 725 | 766.5 | 707 |
| 3.0 | 29 | 5,529.6 | 6,101.3 | 571.7 | 725 | 827.4 | 707 |

### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step

rank 0:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 321.0 | 3,258.1 | 0.583 |
| collective | 130.0 | 926.2 | 0.166 |
| elementwise | 80.0 | 492.5 | 0.088 |
| ssm | 64.0 | 269.8 | 0.048 |
| conv | 64.0 | 235.0 | 0.042 |
| norm | 65.0 | 229.0 | 0.041 |
| memcpy | 76.0 | 154.9 | 0.028 |
| other | 1.0 | 24.6 | 0.004 |

rank 2:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 321.0 | 3,292.6 | 0.601 |
| collective | 130.0 | 766.5 | 0.140 |
| elementwise | 80.0 | 494.9 | 0.090 |
| ssm | 64.0 | 277.8 | 0.051 |
| conv | 64.0 | 235.4 | 0.043 |
| norm | 65.0 | 228.6 | 0.042 |
| memcpy | 76.0 | 155.4 | 0.028 |
| other | 1.0 | 24.6 | 0.004 |

### top 20 kernels, rank 0, per decode step

| short | cls | launches_per_step | us_per_step | mean_us | share |
|---|---|---|---|---|---|
| gemv2T_kernel_val | gemm | 256.0 | 2,893.8 | 11.3 | 0.518 |
| cross_device_reduce_1stage | collective | 129.0 | 907.5 | 7.0 | 0.162 |
| unrolled_elementwise_kernel | elementwise | 70.0 | 438.4 | 6.3 | 0.078 |
| _selective_scan_update_kernel | ssm | 64.0 | 269.8 | 4.2 | 0.048 |
| splitKreduce_kernel | gemm | 64.0 | 261.1 | 4.1 | 0.047 |
| _causal_conv1d_update_kernel | conv | 64.0 | 235.0 | 3.7 | 0.042 |
| triton_red_fused_fused_add_rms_norm_0 | norm | 64.0 | 226.0 | 3.5 | 0.040 |
| memcpy | memcpy | 76.0 | 154.9 | 2.0 | 0.028 |
| Kernel2 | gemm | 1.0 | 103.2 | 103.2 | 0.018 |
| cunn_SoftMaxForward | other | 1.0 | 24.6 | 24.6 | 0.004 |
| ncclDevKernel_AllGather_RING_LL | collective | 1.0 | 18.7 | 18.7 | 0.003 |
| reduce_kernel | elementwise | 1.0 | 18.3 | 18.3 | 0.003 |
| index_elementwise_kernel | elementwise | 2.0 | 13.3 | 6.7 | 0.002 |
| vectorized_elementwise_kernel | elementwise | 4.0 | 11.9 | 3.0 | 0.002 |
| distribution_elementwise_grid_stride_kernel | elementwise | 1.0 | 4.4 | 4.4 | 0.001 |
| elementwise_kernel | elementwise | 1.0 | 3.3 | 3.3 | 0.001 |
| triton_red_fused_rms_norm_1 | norm | 1.0 | 3.1 | 3.1 | 0.001 |
| triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | elementwise | 1.0 | 2.9 | 2.9 | 0.001 |

### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation

| rank | parity | segments_per_step | span_us | busy_us | non_collective_us | collective_us | n_collectives | n_ops | gemm_us | ssm_conv_us |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 32 | 86.0 | 81.1 | 69.3 | 11.8 | 2.0 | 12 | 49.2 | 8.0 |
| 0.0 | 1.0 | 31 | 84.9 | 80.1 | 69.0 | 11.1 | 2.0 | 12 | 49.2 | 7.8 |
| 2.0 | 0.0 | 32 | 86.0 | 81.1 | 70.0 | 11.1 | 2.0 | 12 | 49.8 | 8.1 |
| 2.0 | 1.0 | 31 | 85.0 | 80.2 | 69.7 | 10.5 | 2.0 | 12 | 49.8 | 7.9 |

### fusion candidates (runs of small memory-bound ops), rank 0

| signature | before | after | n_ops | runs_per_step | us_per_step |
|---|---|---|---|---|---|
| memcpy > triton_red_fused_fused_add_rms_norm_0 | cross_device_reduce_1stage | gemv2T_kernel_val | 2 | 63.0 | 347.7 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | cunn_SoftMaxForward | cross_device_reduce_1stage | 24 | 1.0 | 76.6 |
| memcpy > triton_red_fused_fused_add_rms_norm_0 > unrolled_elementwise_kernel > index_elementwise_kernel | cross_device_reduce_1stage | Kernel2 | 4 | 1.0 | 19.8 |
| unrolled_elementwise_kernel > elementwise_kernel | (step start) | cunn_SoftMaxForward | 2 | 1.0 | 9.6 |

### modules (eager trace), rank 0, per decode step

| path | launches_per_step | us_per_step |
|---|---|---|
| execute_context_0(0)_generation_1(1) | 792.0 | 5,504.0 |
| ncclAllGather | 1.0 | 18.7 |

## tp4 B=64 graph

trace `results/traces/traces_v100/mamba-2.8b/tp4/b64_graph/trace.sqlite`; nsys run 105.4 s; 31 decode steps analysed; 100% of GPU ops matched to a launch record, the rest attributed by GPU order (graph nodes).

### per rank, mean per decode step

| rank | steps | busy_us | span_us | gap_us | kernels | collective_us | graph_kernels |
|---|---|---|---|---|---|---|---|
| 0.0 | 31 | 9,976.7 | 10,406.2 | 429.5 | 726 | 1,898.9 | 707 |
| 1.0 | 31 | 9,973.2 | 10,406.3 | 433.1 | 726 | 1,934.4 | 707 |
| 2.0 | 31 | 9,975.7 | 10,406.2 | 430.5 | 726 | 1,896.4 | 707 |
| 3.0 | 31 | 9,974.3 | 10,406.0 | 431.7 | 726 | 1,941.5 | 707 |

### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step

rank 0:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 321.0 | 5,823.7 | 0.584 |
| collective | 130.0 | 1,898.5 | 0.190 |
| ssm | 64.0 | 750.9 | 0.075 |
| elementwise | 81.3 | 657.8 | 0.066 |
| conv | 64.0 | 306.9 | 0.031 |
| norm | 65.0 | 281.0 | 0.028 |
| memcpy | 76.1 | 189.7 | 0.019 |
| other | 1.0 | 70.3 | 0.007 |

rank 2:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 321.0 | 5,826.5 | 0.584 |
| collective | 130.0 | 1,896.0 | 0.190 |
| ssm | 64.0 | 748.9 | 0.075 |
| elementwise | 81.3 | 657.8 | 0.066 |
| conv | 64.0 | 306.7 | 0.031 |
| norm | 65.0 | 281.4 | 0.028 |
| memcpy | 76.1 | 191.1 | 0.019 |
| other | 1.0 | 69.7 | 0.007 |

### top 20 kernels, rank 0, per decode step

| short | cls | launches_per_step | us_per_step | mean_us | share |
|---|---|---|---|---|---|
| Kernel2 | gemm | 257.0 | 5,576.3 | 21.7 | 0.559 |
| cross_device_reduce_1stage | collective | 129.0 | 1,799.7 | 14.0 | 0.180 |
| _selective_scan_update_kernel | ssm | 64.0 | 750.9 | 11.7 | 0.075 |
| unrolled_elementwise_kernel | elementwise | 68.3 | 433.8 | 6.4 | 0.043 |
| _causal_conv1d_update_kernel | conv | 64.0 | 306.9 | 4.8 | 0.031 |
| triton_red_fused_fused_add_rms_norm_0 | norm | 64.0 | 277.3 | 4.3 | 0.028 |
| splitKreduce_kernel | gemm | 64.0 | 247.4 | 3.9 | 0.025 |
| memcpy | memcpy | 76.1 | 189.7 | 2.5 | 0.019 |
| elementwise_kernel | elementwise | 3.0 | 100.4 | 33.5 | 0.010 |
| ncclDevKernel_AllGather_RING_LL | collective | 1.0 | 98.8 | 98.8 | 0.010 |
| cunn_SoftMaxForward | other | 1.0 | 70.3 | 70.3 | 0.007 |
| vectorized_elementwise_kernel | elementwise | 4.9 | 61.0 | 12.4 | 0.006 |
| reduce_kernel | elementwise | 1.0 | 33.8 | 33.8 | 0.003 |
| distribution_elementwise_grid_stride_kernel | elementwise | 1.0 | 19.0 | 19.0 | 0.002 |
| triton_red_fused_rms_norm_1 | norm | 1.0 | 3.7 | 3.7 | 0.000 |
| index_elementwise_kernel | elementwise | 1.0 | 3.6 | 3.5 | 0.000 |
| triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | elementwise | 1.0 | 3.5 | 3.5 | 0.000 |
| vectorized_gather_kernel | elementwise | 1.0 | 2.6 | 2.6 | 0.000 |
| _scatter_gather_elementwise_kernel | elementwise | 0.0 | 0.1 | 2.6 | 0.000 |

### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation

| rank | parity | segments_per_step | span_us | busy_us | non_collective_us | collective_us | n_collectives | n_ops | gemm_us | ssm_conv_us |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 32 | 151.1 | 145.7 | 117.9 | 27.8 | 2.0 | 12 | 87.8 | 16.7 |
| 0.0 | 1.0 | 31 | 152.1 | 146.7 | 119.0 | 27.7 | 2.0 | 12 | 89.2 | 16.4 |
| 2.0 | 0.0 | 32 | 151.1 | 145.7 | 117.9 | 27.8 | 2.0 | 12 | 87.9 | 16.6 |
| 2.0 | 1.0 | 31 | 152.1 | 146.7 | 119.1 | 27.6 | 2.0 | 12 | 89.3 | 16.4 |

### fusion candidates (runs of small memory-bound ops), rank 0

| signature | before | after | n_ops | runs_per_step | us_per_step |
|---|---|---|---|---|---|
| memcpy > triton_red_fused_fused_add_rms_norm_0 | cross_device_reduce_1stage | Kernel2 | 2 | 63.0 | 430.8 |
| reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | vectorized_elementwise_kernel | cross_device_reduce_1stage | 22 | 0.9 | 79.7 |
| elementwise_kernel > elementwise_kernel | (step start) | cunn_SoftMaxForward | 2 | 1.0 | 74.3 |
| memcpy > triton_red_fused_fused_add_rms_norm_0 > unrolled_elementwise_kernel > vectorized_gather_kernel | cross_device_reduce_1stage | Kernel2 | 4 | 1.0 | 15.7 |
| reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > memcpy > index_elementwise_kernel > _scatter_gather_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | vectorized_elementwise_kernel | cross_device_reduce_1stage | 29 | 0.0 | 3.4 |
| reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | vectorized_elementwise_kernel | cross_device_reduce_1stage | 25 | 0.0 | 3.0 |

### modules (eager trace), rank 0, per decode step

| path | launches_per_step | us_per_step |
|---|---|---|
| execute_context_0(0)_generation_64(64) | 740.1 | 8,982.8 |
| execute_context_0(0)_generation_63(63) | 53.2 | 641.5 |
| ncclAllGather | 1.0 | 98.8 |

## tp4 B=8 eager

trace `results/traces/traces_v100/mamba-2.8b/tp4/b8_eager/trace.sqlite`; nsys run 99.0 s; 29 decode steps analysed; 100% of GPU ops matched to a launch record, the rest attributed by GPU order (graph nodes).

### per rank, mean per decode step

| rank | steps | busy_us | span_us | gap_us | kernels | collective_us | graph_kernels |
|---|---|---|---|---|---|---|---|
| 0.0 | 29 | 134,145.8 | 135,065.7 | 919.8 | 793 | 128,684.9 | 0 |
| 1.0 | 29 | 28,691.0 | 134,809.6 | 106,118.6 | 793 | 23,264.4 | 0 |
| 2.0 | 29 | 130,252.0 | 135,068.4 | 4,816.4 | 793 | 124,800.0 | 0 |
| 3.0 | 29 | 115,598.7 | 135,006.8 | 19,408.1 | 793 | 110,139.1 | 0 |

### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step

rank 0:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| collective | 130.0 | 128,684.9 | 0.959 |
| gemm | 386.0 | 4,250.9 | 0.032 |
| elementwise | 83.1 | 319.1 | 0.002 |
| memcpy | 204.1 | 287.9 | 0.002 |
| ssm | 64.0 | 199.0 | 0.001 |
| norm | 65.0 | 193.9 | 0.001 |
| conv | 64.0 | 188.4 | 0.001 |
| other | 1.0 | 24.2 | 0.000 |

rank 2:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| collective | 130.0 | 124,800.0 | 0.958 |
| gemm | 386.0 | 4,248.4 | 0.033 |
| elementwise | 83.1 | 318.7 | 0.002 |
| memcpy | 204.1 | 283.5 | 0.002 |
| ssm | 64.0 | 198.3 | 0.002 |
| norm | 65.0 | 192.7 | 0.001 |
| conv | 64.0 | 188.6 | 0.001 |
| other | 1.0 | 24.2 | 0.000 |

### top 20 kernels, rank 0, per decode step

| short | cls | launches_per_step | us_per_step | mean_us | share |
|---|---|---|---|---|---|
| cross_device_reduce_1stage | collective | 129.0 | 127,992.3 | 992.2 | 0.954 |
| Kernel2 | gemm | 190.8 | 2,956.3 | 15.5 | 0.022 |
| gemmSN_TN_kernel | gemm | 66.2 | 984.8 | 14.9 | 0.007 |
| ncclDevKernel_AllGather_RING_LL | collective | 1.0 | 692.5 | 692.5 | 0.005 |
| splitKreduce_kernel | gemm | 129.0 | 309.9 | 2.4 | 0.002 |
| memcpy | memcpy | 204.1 | 287.9 | 1.4 | 0.002 |
| unrolled_elementwise_kernel | elementwise | 68.1 | 241.5 | 3.5 | 0.002 |
| _selective_scan_update_kernel | ssm | 64.0 | 199.0 | 3.1 | 0.001 |
| fused_add_rms_norm_kernel | norm | 64.0 | 190.3 | 3.0 | 0.001 |
| _causal_conv1d_update_kernel | conv | 64.0 | 188.4 | 2.9 | 0.001 |
| elementwise_kernel | elementwise | 4.0 | 25.2 | 6.3 | 0.000 |
| cunn_SoftMaxForward | other | 1.0 | 24.2 | 24.2 | 0.000 |
| reduce_kernel | elementwise | 1.0 | 17.4 | 17.4 | 0.000 |
| vectorized_elementwise_kernel | elementwise | 4.9 | 14.5 | 2.9 | 0.000 |
| distribution_elementwise_grid_stride_kernel | elementwise | 1.0 | 6.6 | 6.6 | 0.000 |
| indexSelectSmallIndex | elementwise | 1.0 | 6.3 | 6.3 | 0.000 |
| index_elementwise_kernel | elementwise | 1.1 | 3.7 | 3.5 | 0.000 |
| rms_norm_kernel | norm | 1.0 | 3.5 | 3.5 | 0.000 |
| vectorized_gather_kernel | elementwise | 1.0 | 2.1 | 2.1 | 0.000 |
| triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0 | elementwise | 1.0 | 1.7 | 1.7 | 0.000 |

### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation

| rank | parity | segments_per_step | span_us | busy_us | non_collective_us | collective_us | n_collectives | n_ops | gemm_us | ssm_conv_us |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 32 | 2,043.8 | 2,031.3 | 81.8 | 1,949.5 | 2.0 | 15 | 65.0 | 6.1 |
| 0.0 | 1.0 | 32 | 2,035.6 | 2,023.0 | 81.0 | 1,942.0 | 2.0 | 15 | 64.3 | 6.0 |
| 2.0 | 0.0 | 32 | 2,037.0 | 1,971.3 | 81.6 | 1,889.7 | 2.0 | 15 | 64.9 | 6.1 |
| 2.0 | 1.0 | 32 | 2,028.8 | 1,962.2 | 80.9 | 1,881.3 | 2.0 | 15 | 64.3 | 6.0 |

### fusion candidates (runs of small memory-bound ops), rank 0

| signature | before | after | n_ops | runs_per_step | us_per_step |
|---|---|---|---|---|---|
| memcpy > fused_add_rms_norm_kernel | cross_device_reduce_1stage | Kernel2 | 2 | 63.0 | 271.6 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0 > indexSelectSmallIndex > elementwise_kernel > memcpy | cunn_SoftMaxForward | cross_device_reduce_1stage | 26 | 0.9 | 82.0 |
| elementwise_kernel > elementwise_kernel | (step start) | cunn_SoftMaxForward | 2 | 1.0 | 15.5 |
| memcpy > fused_add_rms_norm_kernel > unrolled_elementwise_kernel > vectorized_gather_kernel | cross_device_reduce_1stage | Kernel2 | 4 | 1.0 | 8.4 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > memcpy > index_elementwise_kernel > _scatter_gather_elementwise_kernel > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0 > indexSelectSmallIndex > elementwise_kernel > memcpy | cunn_SoftMaxForward | cross_device_reduce_1stage | 30 | 0.1 | 7.5 |

### modules (eager trace), rank 0, per decode step

| path | launches_per_step | us_per_step |
|---|---|---|
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.x_proj', 'TrainableParams': {'weight': [192, 1280]}, 'Inputs': [[8, 1280]]} | 178.8 | 64,298.8 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.out_proj', 'TrainableParams': {'weight': [2560, 1280]}, 'Inputs': [[8, 1280]]} | 238.3 | 54,993.2 |
| {'Module': 'MambaForCausalLM.backbone.embeddings', 'TrainableParams': {'weight': [12576, 2560]}, 'Inputs': [[8]]} | 4.7 | 3,249.7 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.x_proj', 'TrainableParams': {'weight': [192, 1280]}, 'Inputs': [[5, 1280]]} | 6.6 | 2,426.1 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.out_proj', 'TrainableParams': {'weight': [2560, 1280]}, 'Inputs': [[5, 1280]]} | 8.8 | 2,047.3 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.x_proj', 'TrainableParams': {'weight': [192, 1280]}, 'Inputs': [[7, 1280]]} | 6.6 | 1,682.5 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | 119.2 | 1,606.9 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.out_proj', 'TrainableParams': {'weight': [2560, 1280]}, 'Inputs': [[7, 1280]]} | 8.8 | 1,362.4 |
| ncclAllGather | 1.0 | 692.5 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'TrainableParams': {'A': [1280, 16], 'D': [1280]}, 'Inputs': [[8, 2560], [8, 2560]]} | 238.3 | 652.7 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.dt_proj', 'TrainableParams': {'weight': [1280, 160], 'bias': [1280]}, 'Inputs': [[8, 160]]} | 59.6 | 288.4 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.norm', 'TrainableParams': {'weight': [2560]}, 'Inputs': [[8, 2560], [8, 2560]]} | 58.7 | 174.4 |
| {'Module': 'MambaForCausalLM.backbone.embeddings', 'TrainableParams': {'weight': [12576, 2560]}, 'Inputs': [[7]]} | 0.2 | 115.0 |
| {'Module': 'MambaForCausalLM.backbone.embeddings', 'TrainableParams': {'weight': [12576, 2560]}, 'Inputs': [[5]]} | 0.2 | 111.1 |
| {'Module': 'MambaForCausalLM.logits_processor', 'Inputs': [[8, 2560]]} | 2.8 | 110.2 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[7, 2560]]} | 4.4 | 58.7 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[5, 2560]]} | 4.4 | 57.5 |
| execute_context_0(0)_generation_8(8) | 17.7 | 40.2 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'TrainableParams': {'A': [1280, 16], 'D': [1280]}, 'Inputs': [[7, 2560], [7, 2560]]} | 8.8 | 28.2 |
| {'Module': 'MambaForCausalLM.backbone.layers.*.mixer', 'TrainableParams': {'A': [1280, 16], 'D': [1280]}, 'Inputs': [[5, 2560], [5, 2560]]} | 8.8 | 23.8 |

### one layer, kernels in order (eager trace)

| module | short | cls | dur_us | gridX | blockX | registersPerThread |
|---|---|---|---|---|---|---|
| {'Module': 'MambaForCausalLM.backbone.layers.0.norm', 'TrainableParams': {'weight': [2560]}, 'Inputs': [[8, 2560]]} | rms_norm_kernel | norm | 3.6 | 8 | 320 | 24 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | Kernel2 | gemm | 29.8 | 8 | 128 | 96 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.in_proj', 'TrainableParams': {'weight': [2560, 2560]}, 'Inputs': [[8, 2560]]} | splitKreduce_kernel | gemm | 3.9 | 80 | 32 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer', 'TrainableParams': {'A': [1280, 16], 'D': [1280]}, 'Inputs': [[8, 2560], [8, 2560]]} | _causal_conv1d_update_kernel | conv | 2.9 | 8 | 128 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.x_proj', 'TrainableParams': {'weight': [192, 1280]}, 'Inputs': [[8, 1280]]} | gemmSN_TN_kernel | gemm | 17.1 | 24 | 128 | 72 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.x_proj', 'TrainableParams': {'weight': [192, 1280]}, 'Inputs': [[8, 1280]]} | memcpy | memcpy | 1.2 | - | - | - |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.x_proj', 'TrainableParams': {'weight': [192, 1280]}, 'Inputs': [[8, 1280]]} | cross_device_reduce_1stage | collective | 1,087.4 | 1 | 512 | 40 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.dt_proj', 'TrainableParams': {'weight': [1280, 160], 'bias': [1280]}, 'Inputs': [[8, 160]]} | Kernel2 | gemm | 7.3 | 8 | 128 | 96 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer', 'TrainableParams': {'A': [1280, 16], 'D': [1280]}, 'Inputs': [[8, 2560], [8, 2560]]} | unrolled_elementwise_kernel | elementwise | 6.1 | 3 | 128 | 29 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer', 'TrainableParams': {'A': [1280, 16], 'D': [1280]}, 'Inputs': [[8, 2560], [8, 2560]]} | _selective_scan_update_kernel | ssm | 4.3 | 40 | 128 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.out_proj', 'TrainableParams': {'weight': [2560, 1280]}, 'Inputs': [[8, 1280]]} | Kernel2 | gemm | 15.6 | 8 | 128 | 96 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.out_proj', 'TrainableParams': {'weight': [2560, 1280]}, 'Inputs': [[8, 1280]]} | splitKreduce_kernel | gemm | 2.3 | 80 | 32 | 32 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.out_proj', 'TrainableParams': {'weight': [2560, 1280]}, 'Inputs': [[8, 1280]]} | memcpy | memcpy | 1.3 | - | - | - |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer.out_proj', 'TrainableParams': {'weight': [2560, 1280]}, 'Inputs': [[8, 1280]]} | cross_device_reduce_1stage | collective | 987.1 | 5 | 512 | 40 |
| {'Module': 'MambaForCausalLM.backbone.layers.0.mixer', 'TrainableParams': {'A': [1280, 16], 'D': [1280]}, 'Inputs': [[8, 2560], [8, 2560]]} | memcpy | memcpy | 1.2 | - | - | - |

## tp4 B=8 graph

trace `results/traces/traces_v100/mamba-2.8b/tp4/b8_graph/trace.sqlite`; nsys run 105.0 s; 31 decode steps analysed; 100% of GPU ops matched to a launch record, the rest attributed by GPU order (graph nodes).

### per rank, mean per decode step

| rank | steps | busy_us | span_us | gap_us | kernels | collective_us | graph_kernels |
|---|---|---|---|---|---|---|---|
| 0.0 | 31 | 7,560.8 | 8,122.8 | 562.1 | 791 | 853.0 | 771 |
| 1.0 | 31 | 7,683.6 | 8,135.9 | 452.3 | 791 | 989.2 | 771 |
| 2.0 | 31 | 7,681.0 | 8,136.0 | 455.0 | 791 | 962.0 | 771 |
| 3.0 | 31 | 7,674.9 | 8,135.8 | 460.9 | 791 | 982.9 | 771 |

### kernel classes (rank 0 and, for the split, rank 2 = the other role), us per step

rank 0:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 386.0 | 5,226.3 | 0.691 |
| collective | 130.0 | 853.3 | 0.113 |
| elementwise | 81.3 | 502.9 | 0.066 |
| ssm | 64.0 | 329.1 | 0.044 |
| conv | 64.0 | 233.3 | 0.031 |
| norm | 65.0 | 232.7 | 0.031 |
| memcpy | 76.1 | 161.5 | 0.021 |
| other | 1.0 | 24.4 | 0.003 |

rank 2:

| cls | launches_per_step | us_per_step | share |
|---|---|---|---|
| gemm | 386.0 | 5,233.0 | 0.692 |
| collective | 130.0 | 842.2 | 0.111 |
| elementwise | 81.3 | 504.9 | 0.067 |
| ssm | 64.0 | 328.4 | 0.043 |
| conv | 64.0 | 234.5 | 0.031 |
| norm | 65.0 | 233.0 | 0.031 |
| memcpy | 76.1 | 163.5 | 0.022 |
| other | 1.0 | 24.3 | 0.003 |

### top 20 kernels, rank 0, per decode step

| short | cls | launches_per_step | us_per_step | mean_us | share |
|---|---|---|---|---|---|
| Kernel2 | gemm | 193.0 | 3,587.6 | 18.6 | 0.474 |
| gemmSN_TN_kernel | gemm | 64.0 | 1,183.6 | 18.5 | 0.156 |
| cross_device_reduce_1stage | collective | 129.0 | 815.1 | 6.3 | 0.108 |
| splitKreduce_kernel | gemm | 129.0 | 455.2 | 3.5 | 0.060 |
| unrolled_elementwise_kernel | elementwise | 68.3 | 432.0 | 6.3 | 0.057 |
| _selective_scan_update_kernel | ssm | 64.0 | 329.1 | 5.1 | 0.044 |
| _causal_conv1d_update_kernel | conv | 64.0 | 233.3 | 3.6 | 0.031 |
| triton_red_fused_fused_add_rms_norm_0 | norm | 64.0 | 229.7 | 3.6 | 0.030 |
| memcpy | memcpy | 76.1 | 161.5 | 2.1 | 0.021 |
| ncclDevKernel_AllGather_RING_LL | collective | 1.0 | 38.1 | 38.1 | 0.005 |
| cunn_SoftMaxForward | other | 1.0 | 24.4 | 24.4 | 0.003 |
| elementwise_kernel | elementwise | 3.0 | 22.5 | 7.5 | 0.003 |
| reduce_kernel | elementwise | 1.0 | 17.9 | 17.9 | 0.002 |
| vectorized_elementwise_kernel | elementwise | 4.9 | 14.5 | 2.9 | 0.002 |
| distribution_elementwise_grid_stride_kernel | elementwise | 1.0 | 7.2 | 7.2 | 0.001 |
| index_elementwise_kernel | elementwise | 1.0 | 3.6 | 3.5 | 0.000 |
| triton_red_fused_rms_norm_1 | norm | 1.0 | 3.1 | 3.1 | 0.000 |
| triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | elementwise | 1.0 | 2.7 | 2.7 | 0.000 |
| vectorized_gather_kernel | elementwise | 1.0 | 2.4 | 2.4 | 0.000 |
| _scatter_gather_elementwise_kernel | elementwise | 0.0 | 0.1 | 2.7 | 0.000 |

### layer segments (split at the pre-mixer norm), mean per layer; parity 0/1 = alternating roles under rotation

| rank | parity | segments_per_step | span_us | busy_us | non_collective_us | collective_us | n_collectives | n_ops | gemm_us | ssm_conv_us |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 32 | 119.1 | 113.3 | 100.7 | 12.6 | 2.0 | 13 | 79.8 | 8.8 |
| 0.0 | 1.0 | 31 | 119.1 | 113.4 | 100.9 | 12.5 | 2.0 | 13 | 79.8 | 8.8 |
| 2.0 | 0.0 | 32 | 119.1 | 113.4 | 100.9 | 12.5 | 2.0 | 13 | 79.9 | 8.8 |
| 2.0 | 1.0 | 31 | 119.2 | 113.5 | 101.1 | 12.4 | 2.0 | 13 | 79.9 | 8.8 |

### fusion candidates (runs of small memory-bound ops), rank 0

| signature | before | after | n_ops | runs_per_step | us_per_step |
|---|---|---|---|---|---|
| memcpy > triton_red_fused_fused_add_rms_norm_0 | cross_device_reduce_1stage | Kernel2 | 2 | 63.0 | 357.2 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | cunn_SoftMaxForward | cross_device_reduce_1stage | 24 | 0.9 | 74.8 |
| elementwise_kernel > elementwise_kernel | (step start) | cunn_SoftMaxForward | 2 | 1.0 | 16.4 |
| memcpy > triton_red_fused_fused_add_rms_norm_0 > unrolled_elementwise_kernel > vectorized_gather_kernel | cross_device_reduce_1stage | Kernel2 | 4 | 1.0 | 13.6 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > memcpy > index_elementwise_kernel > _scatter_gather_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | cunn_SoftMaxForward | cross_device_reduce_1stage | 31 | 0.0 | 3.2 |
| distribution_elementwise_grid_stride_kernel > vectorized_elementwise_kernel > reduce_kernel > unrolled_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > vectorized_elementwise_kernel > memcpy > memcpy > memcpy > memcpy > index_elementwise_kernel > unrolled_elementwise_kernel > vectorized_elementwise_kernel > memcpy > vectorized_elementwise_kernel > memcpy > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > unrolled_elementwise_kernel > unrolled_elementwise_kernel > memcpy > unrolled_elementwise_kernel > triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_embedding_ge_lt_masked_fill_mul_sub_unsqueeze_0 | cunn_SoftMaxForward | cross_device_reduce_1stage | 27 | 0.0 | 2.7 |

### modules (eager trace), rank 0, per decode step

| path | launches_per_step | us_per_step |
|---|---|---|
| execute_context_0(0)_generation_8(8) | 800.8 | 6,952.2 |
| execute_context_0(0)_generation_7(7) | 57.5 | 495.8 |
| ncclAllGather | 1.0 | 38.1 |
