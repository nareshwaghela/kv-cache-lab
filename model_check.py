"""CPU smoke test with actual Qwen2.5-0.5B-Instruct weights."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
name = 'Qwen/Qwen2.5-0.5B-Instruct'
model = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True).eval()
tokenizer = AutoTokenizer.from_pretrained(name)
print('revision', model.config._commit_hash, flush=True)
prefix = tokenizer('The project name is Cedar. ' * 12, return_tensors='pt').input_ids
with torch.inference_mode():
    original = model(prefix, use_cache=True).past_key_values
    pairs = [(k, v) for k, v in original]
    size = sum(x.numel() * x.element_size() for pair in pairs for x in pair)
    print('prefix tokens', prefix.size(1), 'cache bytes', size, flush=True)
    for text in ['What is the project name?', 'Repeat the name in lowercase.']:
        from transformers import DynamicCache
        tail = tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids
        full = model(torch.cat([prefix, tail], dim=1), use_cache=False).logits[:, -1]
        cache = DynamicCache.from_legacy_cache(tuple(pairs))
        reused = model(tail, past_key_values=cache, use_cache=True).logits[:, -1]
        print(text, 'max logit delta', (full-reused).abs().max().item(),
              'top tokens', full.argmax().item(), reused.argmax().item(), flush=True)
        torch.testing.assert_close(full, reused, atol=0.002, rtol=0.0001)
