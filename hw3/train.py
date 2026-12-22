"""Fine-tune only LoRA weights on Qwen3.5-0.8B on a single T4."""
import argparse
import json
import math
import time
from importlib.metadata import version
from pathlib import Path

from tools_data import MODEL, REVISION, read_rows
from training_data import batches, collate, encode, make_examples

ATTENTION = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
]
MLP = ["gate_proj", "up_proj", "down_proj"]


def load_adapter_model(args):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {"dtype": torch.float32}
    if args.nf4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0}, **kwargs
    )
    if args.nf4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    config = LoraConfig(
        task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
        bias="none", target_modules=ATTENTION + (MLP if args.layers == "all" else []),
        revision=REVISION,
    )
    model = get_peft_model(model, config)
    model.config.use_cache = False
    model.train()
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise RuntimeError("Unexpected trainable base parameter")
    return model


def loss_sum(base, part, pad_id):
    """Project only answer positions to the 248k vocabulary. Padding is to the right."""
    import torch

    ids, positions, targets = [torch.tensor(v, device="cuda") for v in collate(part, pad_id)]
    hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state
    selected = hidden.flatten(0, 1).index_select(0, positions)
    logits = base.lm_head(selected)
    return torch.nn.functional.cross_entropy(logits, targets, reduction="sum")


def train(args):
    import torch
    from transformers import AutoTokenizer, set_seed

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    examples = make_examples(read_rows(args.train), args.positives, args.seed)
    encoded = encode(tokenizer, examples)
    groups = list(batches(encoded, args.seed, max_tokens=args.micro_tokens))
    model = load_adapter_model(args)
    base = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    print(f"{count:,} trainable parameters, {len(examples)} examples, {len(groups)} updates")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    torch.cuda.synchronize()
    start = time.perf_counter()
    # Compile kernels before timing. No optimizer update or dropout during warm-up.
    with torch.autocast("cuda", dtype=torch.float16):
        warmup = loss_sum(base, groups[0][0], tokenizer.pad_token_id)
    warmup.backward()
    optimizer.zero_grad(set_to_none=True)
    del warmup
    torch.cuda.synchronize()
    warm_seconds = time.perf_counter() - start
    print(f"Warm-up {warm_seconds:.1f}s")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    history = []
    warm_steps = max(1, round(0.05 * len(groups)))
    for step, parts in enumerate(groups, 1):
        progress = (step - warm_steps) / max(1, len(groups) - warm_steps)
        factor = step / warm_steps if step <= warm_steps else 0.55 + 0.45 * math.cos(math.pi * progress)
        optimizer.param_groups[0]["lr"] = lr = args.lr * factor
        tokens = sum(len(item[2]) for part in parts for item in part)
        total_loss = torch.zeros((), device="cuda")
        for part in parts:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_sum(base, part, tokenizer.pad_token_id) / tokens
            total_loss += loss.detach()
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        value = total_loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        history.append(dict(step=step, loss=value, lr=lr, tokens=tokens, skipped=not math.isfinite(norm.item())))
        if step == 1 or step % 5 == 0 or step == len(groups):
            print(f"{step}/{len(groups)} loss={value:.4f} lr={lr:.2g} {elapsed:.1f}s {peak:.2f} GiB", flush=True)

    torch.cuda.synchronize()
    minutes = (time.perf_counter() - start) / 60
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output, safe_serialization=True, save_embedding_layers=False)
    metadata = dict(
        model=MODEL, revision=REVISION, seed=args.seed, rank=args.rank, alpha=2 * args.rank,
        layers=args.layers, nf4=args.nf4, positives=args.positives, examples=len(examples),
        micro_tokens=args.micro_tokens, batch_size=16, lr=args.lr, gpu=torch.cuda.get_device_name(),
        versions={k: version(k) for k in ("torch", "transformers", "peft", "accelerate",
                                          "bitsandbytes", "fla-core", "kernels", "huggingface-hub")},
        trainable_params=count, train_minutes=minutes, peak_memory_gb=peak,
        warmup_seconds=warm_seconds, steps=len(groups), skipped=sum(s["skipped"] for s in history),
        history=history,
    )
    (args.output / "training.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}, {minutes:.2f} minutes, {metadata['skipped']} skipped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/final/adapter"))
    parser.add_argument("--positives", type=int, default=5000)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--layers", choices=["all", "attention"], default="all")
    parser.add_argument("--nf4", action="store_true")
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--micro-tokens", type=int, default=2048)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
