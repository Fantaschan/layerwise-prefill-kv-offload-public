"""Single-request, layer-major Qwen2.5 demo. Run from the notebook directory."""
import argparse
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

P, D, MIB = 0, 1, 1024**2
QUESTION = "资料中记录的校验码是什么？请只回复校验码。"
CODE = "7392"


def options():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--question", default=QUESTION)
    ap.add_argument("--context", type=int, default=4096, help="total input tokens, 0 for plain chat")
    ap.add_argument("--cap-mib", type=int, default=1536)
    ap.add_argument("--max-chunk", type=int, default=2048)
    ap.add_argument("--mode", choices=["host", "direct"], default="host")
    ap.add_argument("--new-tokens", type=int, default=24)
    ap.add_argument("--out", type=Path, default=Path("chat-result.json"))
    a = ap.parse_args()
    if a.interactive:
        question = input("输入问题，直接回车运行 4096 Token 校验码测试\n> ").strip()
        if question:
            a.question, a.context = question, 0
    if not (0 <= a.context <= 32768 and 1 <= a.new_tokens <= 128 and
            1 <= a.max_chunk <= 8192 and a.cap_mib > 0 and a.question.strip()):
        ap.error("Invalid context, generation length, chunk, memory cap, or question")
    return a


def make_input(tok, args):
    marker = "<PAD_RECORDS>"
    text = args.question
    if args.context:
        text = f"资料开头：本次校验码是 {CODE}。请牢记这个数字。\n{marker}\n资料结束。\n{text}"
    messages = [{"role": "system", "content": "你是一个准确的中文助手。"},
                {"role": "user", "content": text}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    if not args.context:
        return encode(prompt)
    start, end = prompt.split(marker, 1)
    left, right = encode(start), encode(end)
    fill = args.context - len(left) - len(right)
    if fill < 0:
        raise ValueError(f"Input needs at least {len(left)+len(right)} tokens, or set --context 0")
    # Repeat neutral data, never the test answer. The question stays in the last chunk.
    notes = encode("站点巡检记录：机房温度正常，设备运行稳定。网络连通，电源指示灯正常。\n"
                   "当日值班记录：检查日志并归档。仓库已清点，门窗已关闭。\n")
    return left + (notes * math.ceil(fill / len(notes)))[:fill] + right


def sync():
    for i in (P, D):
        torch.cuda.synchronize(i)


def bar(used, total):
    n = min(18, round(18 * used / total))
    return "[" + "#" * n + "-" * (18 - n) + "]"


def snapshot(rows, label, cap, host_bytes=0):
    row = {"stage": label, "host_kv_mib": host_bytes / MIB}
    parts = []
    for i, name in [(P, "P"), (D, "D")]:
        used = torch.cuda.memory_allocated(i) / MIB
        total = cap if i == P else torch.cuda.get_device_properties(i).total_memory / MIB
        row[name] = dict(allocated_mib=used, reserved_mib=torch.cuda.memory_reserved(i)/MIB,
                         peak_mib=torch.cuda.max_memory_allocated(i)/MIB,
                         peak_reserved_mib=torch.cuda.max_memory_reserved(i)/MIB)
        parts.append(f"{name} {bar(used,total)} {used:.1f}/{total:.0f}")
    rows.append(row)
    print(f"{label:10s} " + "  ".join(parts) + f"  Host KV {host_bytes/MIB:.1f} MiB", flush=True)


def tile_size(cfg, n, args):
    # A conservative budget for projections, FFN, masks and attention scratch.
    # SDPA backend choice affects the actual workspace, so OOM retries halve the tile.
    room = args.cap_mib * MIB - torch.cuda.memory_allocated(P)
    available = min(room, torch.cuda.mem_get_info(P)[0]) - 64*MIB
    per_query = 2*(4*cfg.intermediate_size + 12*cfg.hidden_size) + (8*cfg.num_attention_heads + 4)*n
    if available < per_query:
        raise RuntimeError("Insufficient memory for a tile and safety margin. Raise --cap-mib.")
    limit = min(args.max_chunk, available // per_query)
    return n if n <= limit else 2**(limit.bit_length()-1)


class LayerKV:
    """One layer only. Earlier chunks remain available until its final query completes."""
    def __init__(self, cfg, n, x, idx):
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        shape = (1, cfg.num_key_value_heads, n, head_dim)
        self.k, self.v = x.new_empty(shape), x.new_empty(shape)
        self.idx = idx
        self.start = 0

    def update(self, k, v, layer_idx, cache_kwargs=None):
        assert layer_idx == self.idx
        lo, hi = self.start, self.start + k.size(2)
        self.k[:, :, lo:hi].copy_(k)
        self.v[:, :, lo:hi].copy_(v)
        return self.k[:, :, :hi], self.v[:, :, :hi]


def run_tile(layer, x, pos, rope, kv, lo, hi):
    kv.start = lo
    # Right-aligned causal attention. A plain is_causal=True on a rectangular
    # matrix would mask part of the prefix.
    mask = None if lo == 0 else (pos[None, :hi] <= pos[lo:hi, None])[None, None]
    result = layer(x[:, lo:hi], attention_mask=mask, position_ids=pos[None, lo:hi],
                   past_key_value=kv, use_cache=True, cache_position=pos[lo:hi],
                   position_embeddings=tuple(t[:, lo:hi] for t in rope))
    x[:, lo:hi].copy_(result[0])


def to_host(t):
    return torch.empty_like(t, device="cpu", pin_memory=True).copy_(t)


def prefill(p, ids, args, report):
    cfg, n = p.config, len(ids)
    x = p.model.embed_tokens(torch.tensor([ids], device="cuda:0"))
    pos = torch.arange(n, device=x.device)
    rope = p.model.rotary_emb(x, pos[None, :])
    host, cache, moves = [], DynamicCache(), report["transfer_bytes"]
    host_bytes = 0
    for idx, layer in enumerate(p.model.layers):
        kv = LayerKV(cfg, n, x, idx)
        tile, lo, sizes = tile_size(cfg, n, args), 0, []
        while lo < n:
            hi = min(n, lo + tile)
            try:
                run_tile(layer, x, pos, rope, kv, lo, hi)
            except torch.cuda.OutOfMemoryError:
                if tile <= 1:
                    raise
                tile = max(1, tile // 2)
                report["retries"] += 1
                continue
            sizes.append(hi-lo)
            lo = hi
        report["tiles"].append(sizes)
        size = 2 * kv.k.numel() * kv.k.element_size()
        if idx == 0:
            print(f"One layer KV {size/MIB:.2f} MiB, {len(sizes)} chunks, first {sizes[0]} tokens.")
            snapshot(report["samples"], "L01 live", args.cap_mib)
        if args.mode == "host":
            host.append((to_host(kv.k), to_host(kv.v)))
            host_bytes += size
            moves["p_to_host"] += size
        else:
            cache.update(kv.k.to("cuda:1"), kv.v.to("cuda:1"), idx)
            moves["p_to_d"] += size
        del kv
        if idx == 0 or (idx+1) % 4 == 0 or idx+1 == cfg.num_hidden_layers:
            snapshot(report["samples"], f"L{idx+1:02d}/{cfg.num_hidden_layers}", args.cap_mib, host_bytes)
    last = p.lm_head(p.model.norm(x[:, -1:])).float()
    del x, pos, rope
    sync()
    done = time.perf_counter()
    if args.mode == "host":
        for idx, (k, v) in enumerate(host):
            cache.update(k.to("cuda:1"), v.to("cuda:1"), idx)
            moves["host_to_d"] += 2 * k.numel() * k.element_size()
        del k, v
        host.clear()
    sync()
    report["post_prefill_handoff_ms"] = (time.perf_counter()-done)*1000
    snapshot(report["samples"], "D ready", args.cap_mib)
    assert all(cache.get_seq_length(i) == n for i in range(cfg.num_hidden_layers))
    return last, cache


def greedy(d, tok, last, cache, count):
    tokens = []
    for _ in range(count):
        nxt = int(last[0, -1].argmax().item())
        tokens.append(nxt)
        if nxt == tok.eos_token_id or len(tokens) == count:
            break
        out = d(input_ids=torch.tensor([[nxt]], device="cuda:1"), past_key_values=cache,
                use_cache=True, logits_to_keep=1)
        last = out.logits
        cache = out.past_key_values
    return tokens


@torch.inference_mode()
def main():
    args = options()
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Two CUDA devices required")
    prop = [torch.cuda.get_device_properties(i) for i in [P, D]]
    torch.cuda.set_per_process_memory_fraction(args.cap_mib*MIB/prop[P].total_memory, P)
    peer = torch.cuda.can_device_access_peer(P, D)
    if args.mode == "direct" and not peer:
        raise SystemExit("CUDA peer access unavailable. Use --mode host for explicit CPU staging.")
    print(f"P=GPU {P}, D=GPU {D}, peer access={peer}. "
          f"Mode={args.mode}. MiB allocated by torch; P scale=cap, D scale=device.")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = make_input(tok, args)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type != "qwen2" or config.use_sliding_window:
        raise ValueError("This demo targets Qwen2 dense causal attention")
    config.sliding_window = None  # the checkpoint has use_sliding_window=false
    def load_model(i):
        return AutoModelForCausalLM.from_pretrained(
            args.model, config=config, torch_dtype=torch.float16, use_safetensors=True,
            local_files_only=True, attn_implementation="sdpa").eval().to(f"cuda:{i}")
    p, d = load_model(P), load_model(D)
    cfg = p.config
    if len(ids) + args.new_tokens > cfg.max_position_embeddings:
        raise ValueError("Context + output exceeds the model limit")
    report = dict(torch=torch.__version__, cuda=torch.version.cuda,
                  devices=[dict(role=r, total_mib=i.total_memory/MIB) for r, i in zip(("P", "D"), prop)],
                  peer=peer, model=config.model_type, dtype="float16", mode=args.mode,
                  cap_mib=args.cap_mib, question=args.question, input_tokens=len(ids),
                  transfer_bytes=dict(p_to_host=0, host_to_d=0, p_to_d=0),
                  samples=[], tiles=[], retries=0)
    for gpu in (P, D):
        torch.cuda.reset_peak_memory_stats(gpu)
    sync()
    snapshot(report["samples"], "weights", args.cap_mib)
    start = time.perf_counter()
    last, cache = prefill(p, ids, args, report)
    ready = time.perf_counter()
    report["prefill_including_transfer_ms"] = (ready-start)*1000
    generated = greedy(d, tok, last, cache, args.new_tokens)
    sync()
    report["generation_ms"] = (time.perf_counter()-ready)*1000
    snapshot(report["samples"], "decoded", args.cap_mib)
    report["tokens"] = generated
    report["answer"] = tok.decode(generated, skip_special_tokens=True)
    if args.context and args.question == QUESTION:
        report["retrieval_ok"] = report["answer"].strip() == CODE
        print(f"Exact code match: {report['retrieval_ok']}")
    print(f"Input {len(ids)} tokens, {len(report['tiles'][0])} chunks in first layer, "
          f"retries {report['retries']}.")
    for i, name in [(P, 'P'), (D, 'D')]:
        print(f"{name} peak allocated {torch.cuda.max_memory_allocated(i)/MIB:.1f} MiB, "
              f"peak reserved {torch.cuda.max_memory_reserved(i)/MIB:.1f} MiB")
    print("Q:", args.question, "\nA:", report["answer"], flush=True)
    del cache
    # The single-GPU reference starts after all PD memory samples and timers.
    torch.cuda.reset_peak_memory_stats(D)
    ref = d(input_ids=torch.tensor([ids], device="cuda:1"), use_cache=True, logits_to_keep=1)
    report["reference_prefill_peak_mib"] = torch.cuda.max_memory_allocated(D)/MIB
    print(f"Single-GPU prefill peak {report['reference_prefill_peak_mib']:.1f} MiB")
    base = greedy(d, tok, ref.logits, ref.past_key_values, args.new_tokens)
    report["reference_answer"] = tok.decode(base, skip_special_tokens=True)
    report["reference_tokens"] = base
    report["same_tokens"] = generated == base
    report["first_logits_max_abs"] = (last.cpu()-ref.logits.float().cpu()).abs().max().item()
    print(f"Single-GPU reference: {report['reference_answer']} | "
          f"same tokens: {generated == base}, max logit diff: {report['first_logits_max_abs']:.6g}")
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    if not report["same_tokens"] or not math.isfinite(report["first_logits_max_abs"]):
        raise SystemExit("Different output from the single-GPU reference. See the JSON report.")


if __name__ == "__main__":
    main()
