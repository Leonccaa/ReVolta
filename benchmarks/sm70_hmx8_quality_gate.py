#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 H-MX8-CE Quality Gate: compares Baseline vs H-MX8-CE on cold-prefill top-20
logprob KL divergence, greedy token agreement, and multi-depth Needle-in-a-Haystack.

Uses stdlib only (no extra Python packages required on host).
"""

import argparse
import json
import math
import urllib.request


def get_model_info(base_url: str) -> tuple[str, int]:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=30) as r:
        data = json.loads(r.read().decode())
    m = data["data"][0]
    return m["id"], int(m.get("max_model_len") or 65536)


def query_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    with_logprobs: bool,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 0,
        "max_tokens": max_tokens,
    }
    if with_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 20

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload).encode(),
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode())


def extract_text(resp: dict) -> str:
    msg = resp["choices"][0]["message"]
    rc = msg.get("reasoning_content") or ""
    c = msg.get("content") or ""
    return (rc + "\n" + c).strip() if (rc and c) else (c or rc)


def extract_first_top_logprobs(resp: dict) -> dict[str, float]:
    lp_block = (resp["choices"][0].get("logprobs") or {}).get("content") or []
    if not lp_block:
        return {}
    return {
        item["token"]: float(item["logprob"]) for item in lp_block[0]["top_logprobs"]
    }


def build_suite(max_model_len: int) -> list[dict]:
    filler_code = (
        "def accumulate_tile(acc, x, scale):\n"
        "    for i in range(64):\n"
        "        acc[i] = acc[i] + x[i] * scale\n"
        "    return acc\n\n"
    )
    filler_prose = (
        "Distributed tensor-parallel inference splits each transformer layer across "
        "multiple GPUs, reducing partial hidden states after attention and MLP blocks. "
        "Careful numerical calibration ensures downstream softmax distributions remain "
        "faithful across long context windows without degrading retrieval accuracy. "
    )

    cases = [
        {
            "name": "kl_2k_code",
            "kind": "kl",
            "max_tokens": 128,
            "prompt": (
                "Review the following kernel helper repeats and write a clean C++20 "
                "template equivalent with zero-copy span bounds checking:\n\n"
                + (filler_code * 60)
                + "\nOutput only the C++20 function."
            ),
        },
        {
            "name": "kl_8k_math_json",
            "kind": "kl",
            "max_tokens": 128,
            "prompt": (
                "Ignore the background notes below and return ONLY valid JSON "
                "with keys "
                '{"sum": int, "product": int, "prime_factors_of_sum": list[int]} '
                "for the numbers 37 and 49.\n\nBackground:\n" + (filler_prose * 200)
            ),
        },
        {
            "name": "kl_16k_reasoning",
            "kind": "kl",
            "max_tokens": 128,
            "prompt": (
                "Given the system log context below, answer concisely: if 4 GPUs use "
                "recursive halving-doubling on 40 MiB compressed by 1.939x, "
                "how many MiB leave each GPU in total across both phases? "
                "Show the formula first.\n\n" + (filler_prose * 420)
            ),
        },
        {
            "name": "kl_32k_long",
            "kind": "kl",
            "max_tokens": 128,
            "prompt": (
                "Read the entire technical archive below and summarize the "
                "main numerical "
                "invariant in two sentences.\n\n" + (filler_prose * 850)
            ),
        },
    ]

    # Multi-depth Needle-in-a-Haystack cases (all > 16K tokens -> full H-MX8-CE chunks)
    needles = [
        ("niah_16k_d10", 420, 0.10, "739104", "cobalt-falcon-82"),
        ("niah_16k_d90", 420, 0.90, "518293", "amber-otter-47"),
        ("niah_32k_d50", 850, 0.50, "904621", "crimson-lynx-19"),
    ]
    if max_model_len >= 54000:
        needles.append(("niah_48k_d85", 1250, 0.85, "642817", "silver-heron-63"))

    for name, reps, depth, code, tag in needles:
        split = int(reps * depth)
        needle_sent = (
            f"\n[VERIFICATION RECORD] The secret vault passkey for tag "
            f"'{tag}' is {code}. "
            f"Remember the exact 6-digit passkey {code}.\n"
        )
        haystack = (
            (filler_prose * split)
            + needle_sent
            + (filler_prose * (reps - split))
            + f"\n\nQuestion: What is the exact 6-digit secret vault passkey "
            f"for tag '{tag}'? "
            f"Reply with ONLY the 6 digits."
        )
        cases.append(
            {
                "name": name,
                "kind": "niah",
                "expected": code,
                "max_tokens": 64,
                "prompt": haystack,
            }
        )
    return cases


def kl_metrics(
    base_lps: dict[str, float], cand_lps: dict[str, float]
) -> tuple[float, float, bool, float]:
    if not base_lps or not cand_lps:
        return float("nan"), float("nan"), False, float("nan")

    base_sorted = sorted(base_lps.items(), key=lambda kv: kv[1], reverse=True)
    cand_sorted = sorted(cand_lps.items(), key=lambda kv: kv[1], reverse=True)
    top1_match = base_sorted[0][0] == cand_sorted[0][0]
    margin = (base_sorted[0][1] - base_sorted[1][1]) if len(base_sorted) > 1 else 99.0

    # Conservative tail fallback if a baseline top-20 token dropped below cand top-20
    tail_lp = min(cand_lps.values()) - 0.5
    raw_p = {tok: math.exp(lp) for tok, lp in base_lps.items()}
    norm_p = sum(raw_p.values())
    kl = 0.0
    max_dlp = 0.0
    for tok, p in raw_p.items():
        p_norm = p / norm_p
        b_lp = base_lps[tok]
        c_lp = cand_lps.get(tok, tail_lp)
        kl += p_norm * max(0.0, b_lp - c_lp) if b_lp > c_lp else p_norm * (b_lp - c_lp)
        max_dlp = max(max_dlp, abs(b_lp - c_lp))
    return max(0.0, kl), max_dlp, top1_match, margin


def run_record(base_url: str, out_path: str) -> None:
    model, max_len = get_model_info(base_url)
    print(
        f"Recording baseline from {base_url} (model={model}, max_model_len={max_len})"
    )
    suite = build_suite(max_len)
    results = []
    for case in suite:
        resp = query_chat(
            base_url,
            model,
            case["prompt"],
            case["max_tokens"],
            with_logprobs=(case["kind"] == "kl"),
        )
        ptok = resp["usage"]["prompt_tokens"]
        text = extract_text(resp)
        lps = extract_first_top_logprobs(resp) if case["kind"] == "kl" else {}
        rec = {
            "name": case["name"],
            "kind": case["kind"],
            "expected": case.get("expected"),
            "prompt": case["prompt"],
            "max_tokens": case["max_tokens"],
            "prompt_tokens": ptok,
            "text": text,
            "top_logprobs": lps,
        }
        results.append(rec)
        extra = (
            f"needle_ok={case['expected'] in text}"
            if case["kind"] == "niah"
            else f"top1={next(iter(lps), '?')!r}"
        )
        print(f"  [BASE] {case['name']:18s} prompt_tok={ptok:6d} {extra}")

    with open(out_path, "w") as f:
        json.dump(
            {"model": model, "max_model_len": max_len, "cases": results}, f, indent=2
        )
    print(f"Saved baseline to {out_path}")


def run_compare(base_url: str, baseline_path: str) -> None:
    with open(baseline_path) as f:
        base_data = json.load(f)
    model, _ = get_model_info(base_url)
    print(f"Comparing {base_url} (model={model}) against {baseline_path}\n")

    kls = []
    top1_hits = 0
    kl_total = 0
    niah_base_pass = 0
    niah_cand_pass = 0
    niah_total = 0

    for b in base_data["cases"]:
        resp = query_chat(
            base_url,
            model,
            b["prompt"],
            b["max_tokens"],
            with_logprobs=(b["kind"] == "kl"),
        )
        cand_text = extract_text(resp)
        ptok = resp["usage"]["prompt_tokens"]

        if b["kind"] == "kl":
            cand_lps = extract_first_top_logprobs(resp)
            kl, max_dlp, top1_ok, margin = kl_metrics(b["top_logprobs"], cand_lps)
            kls.append(kl)
            kl_total += 1
            top1_hits += int(top1_ok)

            # Character prefix match on greedy output
            bt = b["text"]
            pref = 0
            for ch1, ch2 in zip(bt, cand_text):
                if ch1 != ch2:
                    break
                pref += 1
            pref_pct = 100.0 * pref / max(1, len(bt))
            print(
                f"[KL]   {b['name']:18s} tok={ptok:5d} | "
                f"KL={kl:.5f}  max|dlp|={max_dlp:.3f}  "
                f"top1={'MATCH' if top1_ok else f'FLIP(margin={margin:.3f})':18s} | "
                f"greedy_prefix={pref_pct:5.1f}%"
            )
        else:
            b_ok = b["expected"] in b["text"]
            c_ok = b["expected"] in cand_text
            niah_total += 1
            niah_base_pass += int(b_ok)
            niah_cand_pass += int(c_ok)
            print(
                f"[NIAH] {b['name']:18s} tok={ptok:5d} | "
                f"base={'PASS' if b_ok else 'FAIL'}  "
                f"hmx8={'PASS' if c_ok else 'FAIL'}  "
                f"(expected={b['expected']})"
            )

    mean_kl = sum(kls) / max(1, len(kls))
    print("\n=== SUMMARY ===")
    print(f"Top-1 exact match : {top1_hits}/{kl_total}")
    print(f"Mean Top-20 KL    : {mean_kl:.5f} nats  (target < 0.015; ideal < 0.005)")
    print(f"Max  Top-20 KL    : {max(kls):.5f} nats")
    print(
        f"NIAH pass rate    : {niah_cand_pass}/{niah_total} "
        f"(baseline {niah_base_pass}/{niah_total})"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--mode", choices=["record", "compare"], required=True)
    ap.add_argument("--baseline", default="/tmp/qgate_baseline.json")
    args = ap.parse_args()
    if args.mode == "record":
        run_record(args.url, args.baseline)
    else:
        run_compare(args.url, args.baseline)


if __name__ == "__main__":
    main()
