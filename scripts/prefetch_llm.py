"""Download language-model weights + CounterFact once (CPU job), so GPU jobs never wait on the network.
  python scripts/prefetch_llm.py EleutherAI/gpt-j-6b EleutherAI/pythia-6.9b EleutherAI/pythia-12b
Prefers .safetensors when a repo has them, so each model is downloaded once, not in two formats."""
import sys
from huggingface_hub import list_repo_files, snapshot_download

for repo in sys.argv[1:]:
    files = list_repo_files(repo)
    weights = ["*.safetensors", "*.safetensors.index.json"] if any(f.endswith(".safetensors") for f in files) \
        else ["pytorch_model*.bin", "pytorch_model.bin.index.json"]
    path = snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.model", "tokenizer*"] + weights)
    print("OK", repo, weights[0], path, flush=True)

from datasets import load_dataset
print("OK counterfact", len(load_dataset("NeelNanda/counterfact-tracing", split="train")))
print("PREFETCH_OK")
