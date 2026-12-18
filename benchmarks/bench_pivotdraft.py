"""Benchmark mô phỏng PivotDraft (arXiv:2612.18073): 10 bảng.

Chạy: python3 benchmarks/bench_pivotdraft.py
Mặc định: budget 32 node verify/vòng, draft sigma 0,7, proxy sigma 0,15
(proxy FP8 đọc cache target nên gần target hơn draft), split 0,375 ngân
sách cho cây tiếp nối, 4 seed x 4 điểm bắt đầu, episode 256 token.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pivotdraft_lab import Policy, evaluate, implied_cost_per_round  # noqa: E402

SP = 0.15
SPLIT = 0.375


def row(label, r, base=None):
    gain = ""
    if base:
        gain = f" gain={100 * (r['accepted_per_round'] / base - 1):+.1f}%"
    print(f"{label:34s} acc={r['accepted_per_round']:.3f}{gain} "
          f"speedup={r['speedup_vs_ar']:.3f} match={r['token_match']:.3f} "
          f"leaf={r['leaf_rate']:.3f} waste={r['wasted_fraction']:.3f} "
          f"ep_in={r['endpoint_in_tree_rate']:.3f} "
          f"ep_reach={r['endpoint_reached_rate']:.3f} "
          f"trunk={r['trunk_len_per_round']:.2f}/"
          f"{r['trunk_correct_prefix_per_round']:.2f} "
          f"cont_used={r['continuation_used_per_round']:.2f} "
          f"verify={r['verify_nodes_per_round']:.1f}")


def main():
    t0 = time.time()
    print("== 1. Các chế độ, budget 32 (proxy sigma 0,15, split 0,375) ==")
    direct = evaluate(policy=Policy("direct"))
    base = direct["accepted_per_round"]
    row("direct tree", direct)
    row("chain (top_k=1)", evaluate(policy=Policy("chain")), base)
    row("prune only", evaluate(policy=Policy("prune")), base)
    row("pivot", evaluate(policy=Policy("pivot", split=SPLIT),
                          sigma_proxy=SP), base)
    row("pivot noshare", evaluate(policy=Policy("pivot_noshare", split=SPLIT),
                                  sigma_proxy=SP), base)
    row("pivot oracle proxy", evaluate(policy=Policy("pivot", split=SPLIT),
                                       sigma_proxy=0.0), base)

    print("\n== 2. Ngân sách verification ==")
    for b in (8, 16, 32, 64, 128, 256):
        d = evaluate(budget=b, policy=Policy("direct"))
        p = evaluate(budget=b, policy=Policy("pivot", split=SPLIT),
                     sigma_proxy=SP)
        o = evaluate(budget=b, policy=Policy("pivot", split=SPLIT),
                     sigma_proxy=0.0)
        print(f"B={b:4d} direct={d['accepted_per_round']:.3f} "
              f"pivot={p['accepted_per_round']:.3f} "
              f"({100 * (p['accepted_per_round'] / d['accepted_per_round'] - 1):+.1f}%) "
              f"oracle={o['accepted_per_round']:.3f}")

    print("\n== 3. Chia ngân sách: tỉ lệ cho cây tiếp nối (B=32) ==")
    for f in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875):
        r = evaluate(policy=Policy("pivot", split=f), sigma_proxy=SP)
        row(f"split={f}", r, base)

    print("\n== 4. Lỗi proxy sigma_proxy (cascading rejection) ==")
    for sp in (0.0, 0.05, 0.1, 0.15, 0.25, 0.5, 0.75, 1.0, 1.5):
        r = evaluate(policy=Policy("pivot", split=SPLIT), sigma_proxy=sp)
        row(f"sigma_proxy={sp}", r, base)

    print("\n== 5. Chất lượng draft sigma_draft ==")
    for sd in (0.25, 0.5, 0.7, 1.0, 1.5):
        d = evaluate(policy=Policy("direct"), sigma_draft=sd)
        p = evaluate(policy=Policy("pivot", split=SPLIT), sigma_draft=sd,
                     sigma_proxy=SP)
        print(f"sigma_draft={sd} direct={d['accepted_per_round']:.3f} "
              f"pivot={p['accepted_per_round']:.3f} "
              f"({100 * (p['accepted_per_round'] / d['accepted_per_round'] - 1):+.1f}%) "
              f"waste={p['wasted_fraction']:.3f}")

    print("\n== 6. Bề rộng đề xuất top_k (width vs depth) ==")
    for k in (1, 2, 3, 4, 6, 8, 16):
        d = evaluate(policy=Policy("direct", top_k=k))
        p = evaluate(policy=Policy("pivot", split=SPLIT, top_k=k),
                     sigma_proxy=SP)
        print(f"top_k={k:2d} direct={d['accepted_per_round']:.3f} "
              f"pivot={p['accepted_per_round']:.3f} "
              f"({100 * (p['accepted_per_round'] / d['accepted_per_round'] - 1):+.1f}%)")

    print("\n== 7. Giá preview c_proxy (speedup so AR) ==")
    for cp in (0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
        d = evaluate(policy=Policy("direct"), c_proxy=cp)
        p = evaluate(policy=Policy("pivot", split=SPLIT), sigma_proxy=SP,
                     c_proxy=cp)
        print(f"c_proxy={cp:4.2f} direct_speedup={d['speedup_vs_ar']:.3f} "
              f"pivot_speedup={p['speedup_vs_ar']:.3f} "
              f"pivot_cost/round={p['cost_per_round']:.3f}")

    print("\n== 8. Giá verify biên beta (node song song không miễn phí) ==")
    for beta in (0.0, 0.005, 0.01, 0.02, 0.05):
        d = evaluate(policy=Policy("direct"), beta_verify=beta)
        p = evaluate(policy=Policy("pivot", split=SPLIT), sigma_proxy=SP,
                     beta_verify=beta)
        print(f"beta={beta:5.3f} direct_speedup={d['speedup_vs_ar']:.3f} "
              f"pivot_speedup={p['speedup_vs_ar']:.3f}")

    print("\n== 9. Exactness dưới proxy/draft tệ ==")
    for sp, sd in ((0.15, 0.7), (1.0, 1.0), (2.0, 2.0)):
        r = evaluate(policy=Policy("pivot", split=SPLIT), sigma_proxy=sp,
                     sigma_draft=sd)
        row(f"sigma_proxy={sp} sigma_draft={sd}", r, base)

    print("\n== 10. Đảo ngược số liệu bài báo ==")
    for acc, spd in ((16.75, 7.54), (16.75, 13.07), (19.57, 7.54),
                     (19.57, 13.07)):
        print(f"acceptance={acc} speedup={spd}x -> "
              f"cost/round={implied_cost_per_round(acc, spd):.3f} "
              f"forward target")
    print("Hơn cây trực tiếp 9,28-13,87% speedup: nếu acceptance gain "
          "bằng speedup gain thì overhead preview+redraft ~0; mỗi 1% "
          "overhead chi phí/vòng ăn ~1% speedup.")
    print(f"\nTổng thời gian: {time.time() - t0:.1f} giây")


if __name__ == "__main__":
    main()
