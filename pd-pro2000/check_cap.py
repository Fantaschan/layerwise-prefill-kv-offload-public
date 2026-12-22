"""Control run. Use the same P allocator cap and prompt with ordinary single-GPU SDPA."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pd_demo import AutoConfig, AutoModelForCausalLM, AutoTokenizer, MIB, P, make_input, options, torch


@torch.inference_mode()
def main():
    args = options()
    torch.cuda.set_per_process_memory_fraction(
        args.cap_mib * MIB / torch.cuda.get_device_properties(P).total_memory, P)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = make_input(tok, args)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type != "qwen2" or config.use_sliding_window:
        raise ValueError("Expected dense Qwen2")
    config.sliding_window = None
    model = AutoModelForCausalLM.from_pretrained(
        args.model, config=config, local_files_only=True, torch_dtype=torch.float16,
        use_safetensors=True, attn_implementation="sdpa").eval().to("cuda:0")
    data = torch.tensor([ids], device="cuda:0")
    report = dict(input_tokens=len(ids), cap_mib=args.cap_mib,
                  control="full prefill on P", weights_loaded=True)
    torch.cuda.reset_peak_memory_stats(P)
    try:
        out = model(input_ids=data, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize(P)
        report.update(oom=False, kv_tokens=out.past_key_values.get_seq_length())
    except torch.cuda.OutOfMemoryError:
        report.update(oom=True, message="CUDA out of memory during prefill")
    report.update(peak_mib=torch.cuda.max_memory_allocated(P)/MIB,
                  peak_reserved_mib=torch.cuda.max_memory_reserved(P)/MIB)
    print(json.dumps(report, indent=2))
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
