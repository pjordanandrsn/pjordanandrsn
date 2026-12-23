<div align="center">

# Jordan Anderson

**I make large models run on smaller machines.**

![Large models. Smaller machines. Plan, run, measure, and keep the evidence.](assets/research-banner.svg)

[Research](https://cerinamroth.com/ml/) · [Work with me](https://jordananderson.work) · [Hugging Face](https://huggingface.co/pjordanandrsn)

</div>

I build open-source ML systems, GPU kernels, and fixes for the tools they depend on.

## Start with Loggetta

```bash
pip install loggetta
loggetta inspect
loggetta plan Qwen/Qwen3-30B-A3B --seq 2048
```

Before installing PyTorch, run `loggetta inspect --torch-index` to find a build for your NVIDIA driver. [Check model support](https://github.com/pjordanandrsn/loggetta/blob/v0.7.0/PYPI.md#models) or [train on your own data](https://github.com/pjordanandrsn/loggetta/blob/v0.7.0/docs/TRAINING.md).

| Project | What it does | Release |
| :--- | :--- | :--- |
| [**Loggetta**](https://github.com/pjordanandrsn/loggetta) | Plan and run Mixture-of-Experts fine-tuning on one GPU: check the machine, fit the model, and keep a report of each run. | [0.7.0](https://pypi.org/project/loggetta/0.7.0/) |
| [**experts4bit-qlora**](https://github.com/pjordanandrsn/experts4bit-qlora) | Fine-tune and serve large Mixture-of-Experts models on one GPU, with 4-bit experts in GPU memory, RAM or SSD. | [0.60.0](https://pypi.org/project/experts4bit-qlora/0.60.0/) |
| [**grouped-nf4-gemm**](https://github.com/pjordanandrsn/grouped-nf4-gemm) | 4-bit GPU kernels that compute directly on packed Mixture-of-Experts weights, for training and inference. | [0.52.0](https://pypi.org/project/grouped-nf4-gemm/0.52.0/) |

## What fits on a single GPU?

- **Qwen3-30B-A3B on a 12 GB RTX A2000.** With frozen experts in host RAM, one 20-step run peaked at **10.463 GB** of GPU memory. Micro-batch 1 with eight accumulation steps fit. Micro-batch 2 ran out of memory on the shared card. [Setup and limits](https://github.com/pjordanandrsn/experts4bit-qlora/blob/v0.60.0/bench/h2h-2026-10-02/tc3/RESULTS-tc3-a2000-vs-tc1.md)
- **gpt-oss-120b on an L40S.** A separate QLoRA experiment peaked at **9.82 GB** of GPU memory. The full model needed more memory. Its native MXFP4 expert weights streamed from host RAM. All 144 frozen expert tensors stayed byte-identical. [Experiment](https://github.com/pjordanandrsn/grouped-nf4-gemm/blob/v0.52.0/docs/mxfp4/RESULTS-mxfp4-train.md)

## GPU time and elapsed time

In [matched Qwen3-30B-A3B QLoRA runs](https://github.com/pjordanandrsn/experts4bit-qlora/blob/v0.60.0/README.md#what-is-measured) on an RTX 5090, Unsloth used **1.953×** as much GPU kernel time per training step as experts4bit-qlora (e4b). The wall-time ratio was **2.803×** on an AMD EPYC 7713 host. Held-out loss was comparable. Unsloth used less peak GPU memory (24.27 GB vs 26.16 GB).

The October test used 2,048 tokens, micro-batch 2 and four accumulation steps. Both frameworks used the same fp32 adapters, initialization, tokens and software stack. The ratios compare medians of two runs per framework. Elapsed time depends on the host. With packed 4,096-token rows on a different host, the kernel-time ratio was **1.161×** and the wall-time ratio was **1.472×**. [How the timings were corrected](https://github.com/pjordanandrsn/experts4bit-qlora/blob/v0.60.0/bench/tc1/am81-rederive/REDERIVE-REPORT.md) · [Research notes](https://cerinamroth.com/research/)

## Fixes merged upstream

| Project | Contribution |
| :--- | :--- |
| **OpenVINO** | Intel GPU compilation fixes and regression coverage: [#35661](https://github.com/openvinotoolkit/openvino/pull/35661), [#35712](https://github.com/openvinotoolkit/openvino/pull/35712), [#36017](https://github.com/openvinotoolkit/openvino/pull/36017). |
| **bitsandbytes / Axolotl** | Stop checkpointed training from retaining dequantized parameters in the cache: [#1999](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1999), [#3915](https://github.com/axolotl-ai-cloud/axolotl/pull/3915). |
| **Transformers / Unsloth Zoo** | Fix end-of-sequence handling and MoE weight preprocessing: [#47931](https://github.com/huggingface/transformers/pull/47931), [#1082](https://github.com/unslothai/unsloth-zoo/pull/1082). |
| **Unsloth Zoo** | Add selective response-token loss masking (including `</think>`) across text, vision-collator, and MLX paths, with regression tests: [#852](https://github.com/unslothai/unsloth-zoo/pull/852). |
| **zkbugs** | Add the public ZisK signed-remainder soundness bug record: [#97](https://github.com/zksecurity/zkbugs/pull/97). |

Also: [JWST image research](https://cerinamroth.com/jwst/lrds/), [security disclosures](https://cerinamroth.com/disclosures/), and [technical and policy consulting](https://jordananderson.work).

<details>
<summary><strong>Contact and public GPG key</strong></summary>

[Email](mailto:jordan@cerinamroth.com) · [Download public key](https://jordananderson.work/.well-known/jordananderson-pubkey.asc) · [Verify on my website](https://jordananderson.work/#public-key)

Ed25519 · expires 11 June 2028.

```text
DAEF C03B 9188 793C 80E5 20C8 68F0 6663 C7FB 250F
```

</details>
