# KV Cache Lab

How much memory can two requests save by sharing a document prefix? A reproducible Linux experiment for the [Qwen2.5-7B-Instruct architecture](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json).

## Run locally

Use Linux, Python 3.12 and at least 2 GiB of spare RAM for the sweep. The calculator works without NumPy. No model downloads or API keys.

```bash
git clone https://github.com/nareshwaghela/kv-cache-lab.git
cd kv-cache-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python lab.py --lengths 8192 8192 --budget 768
python lab.py --lengths 8192 8192 --shared 6144 --budget 768
python lab.py --sweep > my-run.csv
OPENBLAS_NUM_THREADS=1 python attention.py
```

Lengths include all retained input and output tokens per sequence. Budget means MiB left for cache alone. Set shared to zero unless the runtime actually reuses those slots. The calculator counts slots without enforcing a model context limit.

## Reference run

Linux CPU, AMD EPYC 7763 as reported by the host, Python 3.12.16, NumPy 2.3.5. Each row summarizes three fresh processes from [results.csv](results.csv). RSS is sampled before allocation and after filling one contiguous FP16 array using /proc/self/smaps_rollup.

| Tokens per session | Sessions | Shared tokens | Payload MiB | Median RSS change MiB |
|---:|---:|---:|---:|---:|
|2048|1|0|112|112.004|
|4096|1|0|224|224.004|
|8192|1|0|448|448.008|
|16384|1|0|896|896.008|
|8192|2|0|896|896.004|
|8192|2|6144|560|560.004|
|32768|1|0|1792|1792.004|

Each token costs 2 × 28 layers × 4 KV heads × 128 elements × 2 bytes = 57,344 bytes. The shared case allocates only the unique slots. This simulates ideal reuse and excludes block rounding, allocator reserves, weights and workspace.

[attention.py](attention.py) checks one synthetic grouped-query attention step per session with a shared prefix and two different tails. It compares segmented and concatenated attention with one normalization across all tokens, FP16 storage and FP32 math. See [attention.txt](attention.txt) for the observed errors. Intermediate copies in this check are separate from the allocation sweep.

These experiments measure CPU allocations and numerical agreement. They do not load Qwen weights, measure GPU VRAM, or establish generation speed or model quality. See [vLLM prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) and [Transformers cache strategies](https://huggingface.co/docs/transformers/kv_cache) for runtime considerations.

## Optional pretrained CPU check

[Passing GitHub Actions run](https://github.com/nareshwaghela/kv-cache-lab/actions/runs/52686371223) · [model_check.py](model_check.py)

Unlike the synthetic 7B sweep, this separate test downloads Qwen2.5-0.5B-Instruct and runs two forward comparisons. Allow several GB of free disk and RAM. In a fresh Python 3.12 environment run:

```bash
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install transformers==4.55.4
python model_check.py
```

The run reported revision 7ae557604adf67be50417f59c2c2f167def9a775, 73 prefix tokens and 1,794,048 bytes of KV tensors. Full input vs. cached prefix produced identical top next-token IDs (576 for the first tail, 56648 for the second). Maximum absolute logit differences were 2.96e-5 and 2.50e-5. The script checks numerical closeness and prints the IDs. This checks next-token scores only. DynamicCache may copy tensors as it extends them. The script loads the current model revision and prints its identifier so you can detect drift.
