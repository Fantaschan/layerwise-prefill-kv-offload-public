"""Check the public experimental records using only the Python standard library."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = Path(__file__).with_name("results.zip")
SHA256 = "ebae6f82209c97d05a895fd3e83cd0997abc3bfcadba148ee6c5e7623dc99df4"
# (input tokens, allocator cap in MiB, peak on P, full reference peak)
CASES = {
    "chat-result.json": (32, 1536, 959.50, 959.89),
    "host-4096.json": (4096, 1536, 992.70, 1149.35),
    "host-4096-tight.json": (4096, 1280, 987.07, 1149.35),
    "host-8192.json": (8192, 1536, 1021.85, 1340.42),
    "host-16384.json": (16384, 1130, 1056.14, 1722.54),
}


def check(ok, label):
    if not ok:
        raise ValueError(f"Verification failed for {label}")


def main():
    check(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA256, "archive digest")
    with ZipFile(ARCHIVE) as z:
        for name, (n, cap, peak, reference) in CASES.items():
            record = json.loads(z.read(name))
            check((record["input_tokens"], record["cap_mib"]) == (n, cap), name)
            check(len(record["tiles"]) == 24, name)
            check(all(sum(row) == n and min(row) > 0 for row in record["tiles"]), name)
            size = n * 12288
            check(record["transfer_bytes"] == {
                "p_to_host": size, "host_to_d": size, "p_to_d": 0
            }, name)
            samples = {row["stage"]: row for row in record["samples"]}
            check(samples["L24/24"]["host_kv_mib"] == size / 2**20, name)
            check(round(samples["decoded"]["P"]["peak_mib"], 2) == peak, name)
            check(round(record["reference_prefill_peak_mib"], 2) == reference, name)
            check(record["tokens"] == record["reference_tokens"], name)
            if n > 32:
                check(record["answer"].strip() == "7392", name)
            print(f"PASS  {name:24} P peak {peak:8.2f} MiB  reference {reference:8.2f} MiB")
        control = json.loads(z.read("control.json"))
        check(control["input_tokens"] == 16384 and control["cap_mib"] == 1130, "control")
        check(control["weights_loaded"] and control["oom"], "control outcome")
        print("PASS  16K control loaded the weights and reached the memory limit")


if __name__ == "__main__":
    main()

