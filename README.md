# Hi, I'm diplomatK

I work on **LLM post-training with PyTorch and CUDA**. I’m interested in how much GPU memory a training run really needs, what limits throughput, and when a faster kernel changes the gradients.

## Selected pull requests

### [TorchTurbo · Fine-tuning Ling-3.0-tiny on two RTX 4090s](https://github.com/inclusionAI/TorchTurbo/pull/111)

Halving the loss chunk size cut peak allocated GPU memory by **13.92%**. The surprising part was throughput. With one CPU thread per rank it improved, but with four it dropped slightly.

<details>
<summary>Benchmark results and reproduction steps</summary>

I ran BF16 full fine-tuning with FSDP2, full CPU offload, and a sequence length of 2,048. Each configuration had three runs with 20 warmup steps and 50 measured steps each.

| CPU threads per rank | Chunk 1,024 | Chunk 512 | Change |
| --- | ---: | ---: | ---: |
| 1 | 144.20 tokens/s | 163.74 tokens/s | +13.55% |
| 4 | 301.81 tokens/s | 293.76 tokens/s | −2.67% |

Peak allocated memory fell from 3.342 to 2.877 GiB in both cases. [Reproduce the benchmark](https://github.com/diplomatK/TorchTurbo/blob/76eb4f483a218661ec3018e6659e6559e18f8cd2c/docs/runs/bailing_v3/README_CUDA.md)

</details>

### [AReno · CUDA cross-entropy and gradient accuracy](https://github.com/inclusionAI/AReno/pull/707)

I used tiled cross-entropy to avoid allocating the full logits matrix. A precision fix brought FP32 gradient checks from **89/126 to 126/126** at the same tolerance. The trade-off was 9.38% lower median throughput in two paired FP32 training runs.

### [Ling Cookbook · Diagnosing CUDA and Triton failures](https://github.com/inclusionAI/ling-cookbook/pull/26)

I fine-tuned Ling-3.0-tiny with QLoRA to classify failures and cite the relevant log lines. On 96 synthetic logs from held-out templates, exact matches rose from **26 to 94**. Both misses were out-of-memory errors classified as generic CUDA runtime errors.

[All my public pull requests ↗](https://github.com/pulls?q=is%3Apr+author%3AdiplomatK+is%3Apublic)
