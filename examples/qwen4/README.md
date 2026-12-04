# Qwen4-35B-A3B on HCU

Use SGLang `v0.5.22` (`baa9befa3815`), this plugin, and the corresponding adapter `feat/qwen4` checkout. Prepare the HCU adapter runtime and its native libraries first. This recipe selects a local BF16 checkpoint with `tokenizer-compat/chat_template.jinja`, E5M2 KV and built-in NEXTN. The example uses the launch switches exercised for correctness; experimental HC, decode MQA and LightOp Top512 defaults here remain off.

```bash
export HCU_ADAPTER_SRC=/path/to/adapter-das
export SGLANG_SRC=/path/to/official-v0.5.22
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
HIP_VISIBLE_DEVICES=4,5,6,7 bash examples/qwen4/launch.sh 4 31914 mtp
# After stopping it, for TP8:
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash examples/qwen4/launch.sh 8 31918 mtp
```

In a separate shell with EvalScope 1.15.1, run the full default GSM8K main/test split. Keep the same published testcase cache and a different work-dir for each configuration. For the TP4 reference use `no_mtp` in the launcher, with all other switches unchanged.

```bash
evalscope eval --eval-type openai_api --model qwen4-35b-a3b \
  --api-url http://127.0.0.1:31914/v1 --api-key EMPTY_TOKEN \
  --datasets gsm8k --seed 42 --eval-batch-size 16 \
  --generation-config '{"max_tokens":4096,"temperature":0,"top_p":1,"seed":1234,"timeout":360}' \
  --dataset-dir ./gsm8k-data --work-dir ./gsm8k-tp4-mtp --no-timestamp
```

TP8 uses the URL with port 31918. Confirm both auto-detected parsers are `qwen4` and that each rank logs `ratio=4 rows=5 ring=8` for MTP. Save predictions and reviews, including finish reasons and differences paired by testcase. A valid result has 1,319 predictions and reviews, with any truncated items accounted for. For longer-context performance, rerun the same workloads with one candidate route enabled at a time; the GSM8K output check does not exercise all long-context kernels. The QSA long window here is limited to aggregated serving; PD keeps its legacy behavior.
