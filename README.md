# Jordan Anderson

**I get large models running on the hardware you have.**

I am an independent engineer. I work where a model meets the machine: memory, GPU kernels and quantized weights. I build Loggetta, and I fix the open-source libraries that work depends on.

[Work with me](https://jordananderson.work) · [Software and research](https://cerinamroth.com) · [Hugging Face](https://huggingface.co/pjordanandrsn)

## Loggetta

Fine-tune a large Mixture-of-Experts model on one NVIDIA card, with one command.

```bash
pip install loggetta
loggetta train Qwen/Qwen3-30B-A3B --dataset rows.jsonl
```

Loggetta checks your machine, picks the fastest way of training that should fit your card, and saves an adapter you can load. It needs Linux, an NVIDIA card and a C compiler.

Qwen3-30B-A3B has 30 billion parameters. Each run fine-tuned it on 1,750 short examples, from the command above to a saved adapter, with nothing set by hand:

| Card | Start to saved adapter |
| :--- | ---: |
| RTX 3060, 12 GB | 45 and 51 min |
| RTX A4000, 16 GB | 34 and 44 min |
| RTX 4090, 24 GB | 10 and 17 min |
| RTX 5090, 32 GB | 8 min |

Two times are two machines with the same card. The rows had 1,024 tokens; longer rows were not timed. [How the times were measured](https://github.com/pjordanandrsn/loggetta/blob/v0.8.0/docs/TIMES.md) · [Model support](https://github.com/pjordanandrsn/loggetta/blob/v0.8.0/PYPI.md#models) · [Documentation](https://cerinamroth.com/ml/)

On a card the model fits on, Unsloth was faster in the latest test, on 24 December 2026 on an RTX 5090. Loggetta’s case is the card the model does not fit on, and the run you do not want to tune by hand. [That test, and the earlier ones with their corrections](https://cerinamroth.com/research/archive/)

| Package | What it does | Release |
| :--- | :--- | :--- |
| [**Loggetta**](https://github.com/pjordanandrsn/loggetta) | Plan and run Mixture-of-Experts fine-tuning on one GPU: check the machine, fit the model, and keep a report of each run. | [0.8.0](https://pypi.org/project/loggetta/0.8.0/) |
| [**experts4bit-qlora**](https://github.com/pjordanandrsn/experts4bit-qlora) | Fine-tune and serve large Mixture-of-Experts models on one GPU, with 4-bit experts in GPU memory, RAM or SSD. | [0.61.0](https://pypi.org/project/experts4bit-qlora/0.61.0/) |
| [**grouped-nf4-gemm**](https://github.com/pjordanandrsn/grouped-nf4-gemm) | 4-bit GPU kernels that compute directly on packed Mixture-of-Experts weights, for training and inference. | [0.54.0](https://pypi.org/project/grouped-nf4-gemm/0.54.0/) |

## Fixes merged upstream

| Project | Contribution |
| :--- | :--- |
| **OpenVINO** | Keep Intel GPU inference on the GPU when a driver drops an OpenCL operation, with a regression test: [#35661](https://github.com/openvinotoolkit/openvino/pull/35661), [#35712](https://github.com/openvinotoolkit/openvino/pull/35712), [#36017](https://github.com/openvinotoolkit/openvino/pull/36017). Input validation for internal operations: [#36543](https://github.com/openvinotoolkit/openvino/pull/36543). [The case](https://cerinamroth.com/ml/openvino/) |
| **bitsandbytes / Axolotl** | Stop checkpointed training from retaining dequantized parameters in the cache: [#1999](https://github.com/bitsandbytes-foundation/bitsandbytes/pull/1999), [#3915](https://github.com/axolotl-ai-cloud/axolotl/pull/3915). |
| **Transformers / Unsloth Zoo** | Fix end-of-sequence handling and MoE weight preprocessing: [#47931](https://github.com/huggingface/transformers/pull/47931), [#1082](https://github.com/unslothai/unsloth-zoo/pull/1082). |
| **Unsloth Zoo** | Add selective response-token loss masking (including `</think>`) across text, vision-collator, and MLX paths, with regression tests: [#852](https://github.com/unslothai/unsloth-zoo/pull/852). |
| **zkbugs** | Add the public ZisK signed-remainder soundness bug record: [#97](https://github.com/zksecurity/zkbugs/pull/97). |

## Also

- **Security.** I have reported missing constraints in three zero-knowledge virtual machines, and all three are now fixed. The ZisK team published one report as a Critical advisory and credited me as a reporter. [The reports](https://cerinamroth.com/disclosures/)
- **Astronomy.** LRD Watch DR1 is a catalogue of 1,305 compact red sources from public James Webb images, each with its own page. [The explorer](https://cerinamroth.com/jwst/lrds/)

<details>
<summary><strong>Contact and public GPG key</strong></summary>

[Email](mailto:jordan@cerinamroth.com) · [Download public key](https://jordananderson.work/.well-known/jordananderson-pubkey.asc) · [Verify on my website](https://jordananderson.work/#public-key)

Ed25519 · expires 11 June 2028.

```text
DAEF C03B 9188 793C 80E5 20C8 68F0 6663 C7FB 250F
```

</details>
