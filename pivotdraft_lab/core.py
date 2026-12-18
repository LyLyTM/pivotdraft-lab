"""Mô phỏng cơ chế PivotDraft (arXiv:2612.18073).

Speculative decoding cây dưới ngân sách verification cố định đánh đổi bề
rộng nhánh với độ sâu đường đi: khi verification chạm lá, target chỉ phát
thêm một bonus token. PivotDraft thêm một giai đoạn preview-and-redraft
trước verification một lượt: một proxy rẻ (FP8, chia sẻ KV cache với
target) lần theo một trunk tạm thời trong cây draft, dự đoán endpoint
trong cây (lá) hoặc ngoài cây (token proxy chọn mà cây không có), rồi
drafter mở một cây con tiếp nối từ endpoint đó trước khi target verify
toàn bộ trong một lượt. Bài báo tuyên bố exact token-level so với bản
tham chiếu cùng bề rộng, acceptance length 16,75–19,57, speedup
7,54–13,07× so với autoregressive, hơn cây trực tiếp tốt nhất
9,28–13,87%.

Hai rủi ro bài báo nêu: redraft trong cùng vòng có thể tốn chi phí
duplicate prefix-cache, và lỗi proxy gây cascading rejection (cây con
tiếp nối mọc từ một trunk sai thì toàn bộ bị bỏ). Mô phỏng đo đúng các
trục đó: chia ngân sách cố định giữa cây đầu và cây tiếp nối, lỗi proxy,
chi phí preview, duplicate prefix khi không chia sẻ cache — và kiểm chứng
exactness (chuỗi phát ra phải trùng greedy của target bất kể proxy sai
thế nào, khác cơ chế cứu sibling không exact).

Mô hình tổng hợp: Markov bậc 2 trên vocab V token chia cụm. Logits target
theo ngữ cảnh (a2, a1). Draft = target logits + sigma_draft*noise theo
ngữ cảnh; proxy = target logits + sigma_proxy*noise (proxy đọc cache của
target nên thường gần target hơn draft: sigma_proxy < sigma_draft). Cây
draft chọn node theo cumulative draft probability kiểu DDTree. Python
thuần, seed cố định, cache theo ngữ cảnh.
"""

import heapq
import math
import random
import zlib


def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


class World:
    """Target/draft/proxy Markov bậc 2 với cấu trúc cụm token gần nghĩa."""

    def __init__(self, seed=0, vocab=64, clusters=8, sigma_draft=0.7,
                 sigma_proxy=0.25, temp_target=0.6, temp_draft=1.0,
                 cluster_scale=0.9, bigram_scale=1.0, context_scale=0.6):
        rng = random.Random(seed)
        self.vocab = vocab
        self.clusters = clusters
        self.cluster_of = [i * clusters // vocab for i in range(vocab)]
        self.affinity = [[rng.gauss(0, cluster_scale) for _ in range(clusters)]
                         for _ in range(clusters)]
        self.affinity2 = [[rng.gauss(0, context_scale)
                           for _ in range(clusters)]
                          for _ in range(clusters)]
        self.bigram = [[rng.gauss(0, bigram_scale) for _ in range(vocab)]
                       for _ in range(vocab)]
        self.pref = [rng.gauss(0, 0.5) for _ in range(vocab)]
        self.sigma_draft = sigma_draft
        self.sigma_proxy = sigma_proxy
        self.temp_target = temp_target
        self.temp_draft = temp_draft
        self._p_cache = {}
        self._q_cache = {}
        self._r_cache = {}
        self._argmax_cache = {}
        self._proxy_argmax_cache = {}
        self._rank_cache = {}

    def logits(self, ctx):
        a2, a1 = ctx
        ca1, ca2 = self.cluster_of[a1], self.cluster_of[a2]
        return [self.affinity[ca1][self.cluster_of[b]] + self.bigram[a1][b]
                + self.affinity2[ca2][self.cluster_of[b]] + self.pref[b]
                for b in range(self.vocab)]

    def p(self, ctx):
        if ctx not in self._p_cache:
            self._p_cache[ctx] = softmax(
                [x / self.temp_target for x in self.logits(ctx)])
        return self._p_cache[ctx]

    def _noisy(self, ctx, sigma, salt):
        # Noise cố định theo ngữ cảnh (mô hình cố định, không lấy mẫu lại).
        # Hướng nhiễu cố định theo ngữ cảnh; sigma chỉ đổi độ lớn, để
        # quét sigma là so sánh cùng một mô hình lệch dần, không rút lại.
        seed = zlib.crc32(repr((ctx, salt)).encode())
        rng = random.Random(seed)
        base = self.logits(ctx)
        return softmax([(base[b] + sigma * rng.gauss(0, 1)) / self.temp_draft
                        for b in range(self.vocab)])

    def q(self, ctx):
        """Phân phối draft."""
        if ctx not in self._q_cache:
            self._q_cache[ctx] = self._noisy(ctx, self.sigma_draft, "draft")
        return self._q_cache[ctx]

    def r(self, ctx):
        """Phân phối proxy (FP8 đọc cache target)."""
        if ctx not in self._r_cache:
            self._r_cache[ctx] = self._noisy(ctx, self.sigma_proxy, "proxy")
        return self._r_cache[ctx]

    def argmax(self, ctx):
        if ctx not in self._argmax_cache:
            p = self.p(ctx)
            self._argmax_cache[ctx] = max(range(self.vocab), key=lambda b: p[b])
        return self._argmax_cache[ctx]

    def proxy_argmax(self, ctx):
        if ctx not in self._proxy_argmax_cache:
            r = self.r(ctx)
            self._proxy_argmax_cache[ctx] = max(
                range(self.vocab), key=lambda b: r[b])
        return self._proxy_argmax_cache[ctx]

    def q_rank(self, ctx):
        if ctx not in self._rank_cache:
            q = self.q(ctx)
            self._rank_cache[ctx] = sorted(range(self.vocab),
                                           key=lambda b: -q[b])
        return self._rank_cache[ctx]

    def greedy_rollout(self, ctx, length):
        out = []
        a2, a1 = ctx
        for _ in range(length):
            nxt = self.argmax((a2, a1))
            out.append(nxt)
            a2, a1 = a1, nxt
        return out


class Node:
    __slots__ = ("token", "parent", "children", "path_prob", "depth", "ctx",
                 "origin")

    def __init__(self, token, parent, path_prob, depth, ctx, origin="tree"):
        self.token = token
        self.parent = parent
        self.children = {}
        self.path_prob = path_prob
        self.depth = depth
        self.ctx = ctx
        self.origin = origin  # "tree" | "endpoint" | "continuation"


def expand(world, root, budget, top_k=8, origin="tree"):
    """Mở thêm tối đa `budget` node dưới `root` theo cumulative draft
    probability (best-first kiểu DDTree). Trả số node đã thêm."""
    heap = []
    counter = 0

    def push(parent):
        nonlocal counter
        q = world.q(parent.ctx)
        for child in world.q_rank(parent.ctx)[:top_k]:
            path_prob = parent.path_prob * q[child]
            heapq.heappush(heap, (-path_prob, counter, parent, child,
                                  path_prob))
            counter += 1

    push(root)
    added = 0
    while heap and added < budget:
        _, _, parent, child, path_prob = heapq.heappop(heap)
        if child in parent.children:
            continue
        node = Node(child, parent, path_prob, parent.depth + 1,
                    (parent.ctx[1], child), origin=origin)
        parent.children[child] = node
        added += 1
        push(node)
    return added


def count_nodes(root):
    return sum(1 + count_nodes(c) for c in root.children.values())


class Policy:
    """direct | prune | pivot | pivot_noshare | chain.

    split: tỉ lệ ngân sách dành cho cây tiếp nối (pivot). top_k: bề rộng
    đề xuất mỗi node (chain ép top_k=1: đường sâu hẹp).
    """

    def __init__(self, mode="pivot", split=0.5, top_k=8):
        self.mode = mode
        self.split = split
        self.top_k = 1 if mode == "chain" else top_k


def _preview_trunk(world, root):
    """Proxy lần trunk: đi theo proxy argmax; dừng ở lá trong cây
    (endpoint in-tree) hoặc token đầu tiên ngoài cây (endpoint off-tree,
    node mới được gắn vào). Trả (endpoint, trunk_tokens, in_tree, steps)."""
    node = root
    trunk = []
    steps = 0
    while True:
        t = world.proxy_argmax(node.ctx)
        steps += 1
        trunk.append(t)
        if t in node.children:
            node = node.children[t]
            if not node.children:
                return node, trunk, True, steps
        else:
            endpoint = Node(t, node, node.path_prob, node.depth + 1,
                            (node.ctx[1], t), origin="endpoint")
            node.children[t] = endpoint
            return endpoint, trunk, False, steps


def _prune_to_trunk(root, trunk):
    """Giữ trunk + con trực tiếp của các node trên trunk; cắt mọi
    descendant sâu hơn ngoài trunk (pruning không thêm được token vượt lá,
    và còn mất đường sâu khi target rẽ khỏi trunk)."""
    node = root
    kept = 0
    for t in trunk:
        if t not in node.children:
            break
        for child in node.children.values():
            kept += 1
            if child.token != t:
                child.children = {}
        node = node.children[t]
    return kept


def run_round(world, ctx, budget, policy):
    """Một vòng speculative decoding. Trả (tokens phát ra, info).

    Verification luôn exact: đi theo argmax của target trong cây hợp nhất
    rồi phát bonus token tại điểm dừng — proxy/draft sai chỉ tốn ngân sách,
    không đổi chuỗi phát ra.
    """
    root = Node(ctx[1], None, 1.0, 0, ctx)
    info = {"mode": policy.mode, "budget": budget, "preview_steps": 0,
            "endpoint_in_tree": None, "trunk_len": 0,
            "trunk_correct_prefix": 0, "continuation_nodes": 0,
            "continuation_used": 0, "continuation_wasted": 0,
            "duplicate_nodes": 0, "verify_nodes": 0, "leaf_reached": False,
            "endpoint_reached": False}
    endpoint = None
    if policy.mode in ("direct", "chain"):
        expand(world, root, budget, top_k=policy.top_k)
    elif policy.mode == "prune":
        expand(world, root, budget, top_k=policy.top_k)
        endpoint, trunk, in_tree, steps = _preview_trunk(world, root)
        info.update(preview_steps=steps, endpoint_in_tree=in_tree,
                    trunk_len=len(trunk))
        if not in_tree:
            # Endpoint ngoài cây bị prune bỏ: pruning không redraft.
            del endpoint.parent.children[endpoint.token]
            trunk = trunk[:-1]
        _prune_to_trunk(root, trunk)
        endpoint = None
    elif policy.mode in ("pivot", "pivot_noshare"):
        b_cont = int(round(budget * policy.split))
        b_tree = budget - b_cont
        expand(world, root, b_tree, top_k=policy.top_k)
        endpoint, trunk, in_tree, steps = _preview_trunk(world, root)
        info.update(preview_steps=steps, endpoint_in_tree=in_tree,
                    trunk_len=len(trunk))
        cont_budget = b_cont - (0 if in_tree else 1)  # endpoint tốn 1 node
        if cont_budget < 0:
            # split=0: không còn ngân sách cho endpoint ngoài cây.
            del endpoint.parent.children[endpoint.token]
            endpoint = None
            cont_budget = 0
        if policy.mode == "pivot_noshare":
            # Không chia sẻ prefix cache: redraft phải dựng lại trunk,
            # các node trùng lặp ăn vào ngân sách tiếp nối.
            dup = min(len(trunk), max(cont_budget, 0))
            info["duplicate_nodes"] = dup
            cont_budget -= dup
        added = (expand(world, endpoint, max(cont_budget, 0),
                        top_k=policy.top_k, origin="continuation")
                 if endpoint is not None else 0)
        info["continuation_nodes"] = added + (
            0 if in_tree or endpoint is None else 1)
    else:
        raise ValueError(policy.mode)

    if info["trunk_len"]:
        truth = world.greedy_rollout(ctx, info["trunk_len"])
        # trunk tokens suy từ endpoint/trunk đã lưu trong info qua preview;
        # tính lại prefix đúng từ đường endpoint (pivot) hoặc bỏ qua (prune).
        if endpoint is not None:
            path = []
            node = endpoint
            while node is not None and node.parent is not None:
                path.append(node.token)
                node = node.parent
            path.reverse()
            correct = 0
            for a, b in zip(path, truth):
                if a != b:
                    break
                correct += 1
            info["trunk_correct_prefix"] = correct

    info["verify_nodes"] = count_nodes(root)
    emitted = []
    node = root
    while True:
        t_star = world.argmax(node.ctx)
        if t_star in node.children:
            node = node.children[t_star]
            emitted.append(t_star)
            if endpoint is not None and node is endpoint:
                info["endpoint_reached"] = True
            if node.origin == "continuation":
                info["continuation_used"] += 1
            if not node.children:
                info["leaf_reached"] = True
                emitted.append(world.argmax(node.ctx))  # bonus token
                break
            continue
        emitted.append(t_star)  # bonus token tại mismatch
        break
    if info["continuation_nodes"] and not info["endpoint_reached"]:
        info["continuation_wasted"] = info["continuation_nodes"]
    return emitted, info


def round_cost(info, c_proxy=0.05, c_draft=0.02, beta_verify=0.01):
    """Chi phí một vòng quy về forward của target (AR = 1/token).

    Verification song song: 1 + beta*(nodes-1). Preview: mỗi bước proxy
    c_proxy. Draft/redraft: mỗi node c_draft (block drafter song song nên
    rẻ). Duplicate prefix tính thêm như node draft + verify.
    """
    verify = 1.0 + beta_verify * max(info["verify_nodes"] - 1, 0)
    draft_nodes = info["verify_nodes"] + info["duplicate_nodes"]
    return (verify + c_proxy * info["preview_steps"]
            + c_draft * draft_nodes)


def run_episode(world, ctx, budget, policy, max_tokens=256,
                c_proxy=0.05, c_draft=0.02, beta_verify=0.01):
    emitted, rounds = [], 0
    agg = {"preview_steps": 0, "continuation_nodes": 0,
           "continuation_used": 0, "continuation_wasted": 0,
           "duplicate_nodes": 0, "verify_nodes": 0, "trunk_len": 0,
           "trunk_correct_prefix": 0, "endpoint_in_tree": 0,
           "endpoint_rounds": 0, "endpoint_reached": 0, "leaf_reached": 0,
           "cost": 0.0}
    cur = ctx
    while len(emitted) < max_tokens:
        tokens, info = run_round(world, cur, budget, policy)
        rounds += 1
        emitted.extend(tokens)
        for t in tokens:
            cur = (cur[1], t)
        for k in agg:
            if k == "cost":
                agg[k] += round_cost(info, c_proxy, c_draft, beta_verify)
            elif k == "endpoint_in_tree":
                agg[k] += 1 if info["endpoint_in_tree"] else 0
            elif k == "endpoint_rounds":
                agg[k] += 1 if info["endpoint_in_tree"] is not None else 0
            elif k in ("endpoint_reached", "leaf_reached"):
                agg[k] += 1 if info[k] else 0
            else:
                agg[k] += info[k]
    emitted = emitted[:max_tokens]
    oracle = world.greedy_rollout(ctx, len(emitted))
    token_match = (sum(1 for a, b in zip(emitted, oracle) if a == b)
                   / max(len(emitted), 1))
    out = {"tokens": emitted, "rounds": rounds,
           "accepted_per_round": len(emitted) / max(rounds, 1),
           "token_match": token_match,
           "speedup_vs_ar": len(emitted) / max(agg["cost"], 1e-9),
           "cost_per_round": agg["cost"] / max(rounds, 1)}
    for k, v in agg.items():
        if k != "cost":
            out[k + "_per_round"] = v / max(rounds, 1)
    out["endpoint_in_tree_rate"] = (agg["endpoint_in_tree"]
                                    / max(agg["endpoint_rounds"], 1))
    out["endpoint_reached_rate"] = agg["endpoint_reached"] / max(rounds, 1)
    out["leaf_rate"] = agg["leaf_reached"] / max(rounds, 1)
    out["wasted_fraction"] = (agg["continuation_wasted"]
                              / max(agg["continuation_nodes"], 1))
    return out


def evaluate(seeds=(0, 1, 2, 3), budget=32, policy=None, max_tokens=256,
             starts=((0, 8), (16, 24), (32, 40), (48, 56)), **kw):
    policy = policy or Policy()
    rows = []
    for seed in seeds:
        world = World(seed=seed, **{k: v for k, v in kw.items()
                                    if k in World.__init__.__code__.co_varnames})
        cost_kw = {k: v for k, v in kw.items()
                   if k in ("c_proxy", "c_draft", "beta_verify")}
        for start in starts:
            rows.append(run_episode(world, start, budget, policy,
                                    max_tokens, **cost_kw))
    keys = [k for k in rows[0] if k != "tokens"]
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


def implied_cost_per_round(acceptance, speedup):
    """Đảo ngược số liệu bài báo: chi phí mỗi vòng (forward target tương
    đương) = acceptance length / speedup so với AR."""
    return acceptance / speedup
