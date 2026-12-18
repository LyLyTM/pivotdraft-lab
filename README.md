# pivotdraft-lab

Mô phỏng cơ chế **PivotDraft — Redrafting Beyond the First Tree in
Speculative Decoding** ([arXiv:2612.18073](https://arxiv.org/abs/2612.18073),
nộp 11/12/2026): dưới ngân sách verification cố định, speculative decoding
cây đánh đổi bề rộng nhánh với độ sâu, và khi verification chạm lá target
chỉ phát thêm một bonus token. PivotDraft thêm giai đoạn preview-and-redraft
trước verification một lượt: proxy FP8 chia sẻ KV cache với target lần một
trunk tạm thời, dự đoán endpoint trong cây (lá) hoặc ngoài cây, rồi drafter
mở cây con tiếp nối từ endpoint trước khi target verify toàn bộ. Bài báo:
acceptance length 16,75–19,57, speedup 7,54–13,07× so với autoregressive,
hơn cây trực tiếp tốt nhất 9,28–13,87%, exact token-level.

Repo đo các trục bài báo nêu là rủi ro — duplicate prefix-cache khi redraft
trong cùng vòng và cascading rejection từ lỗi proxy — bằng mô hình Markov
bậc 2 tổng hợp (vocab 64, draft = target + nhiễu σ_draft, proxy = target +
nhiễu σ_proxy nhỏ hơn vì đọc cache target, cây cumulative-probability kiểu
DDTree, verification greedy exact). Python thuần, không phụ thuộc.

## Kết quả chính (benchmark 10 bảng, 4 seed × 4 điểm bắt đầu, ~26 giây)

Mặc định: budget 32 node/vòng, σ_draft=0,7, σ_proxy=0,15, split 0,375 ngân
sách cho cây tiếp nối.

- **Gain có thật, đúng cỡ bài báo, và exact tuyệt đối**: direct 3,468
  token/vòng → pivot 4,084 (**+17,7%**, bài báo +9,28–13,87% speedup so cây
  trực tiếp), token-match với greedy oracle **1,000** ở mọi chế độ kể cả
  σ_proxy=σ_draft=2 (acceptance sụp −35,7% nhưng chuỗi không lệch một
  token — khác hẳn cơ chế cứu sibling không exact). Proxy oracle
  (σ_proxy=0): 4,570 (+31,8%), waste 0.
- **Cascading rejection là vách đá theo lỗi proxy**: σ_proxy 0,05–0,15 gain
  giữ +17,7–18,0% nhưng waste (tỉ lệ vòng endpoint không được target chạm
  tới, toàn bộ cây tiếp nối bị bỏ) đã 0,25–0,37; σ_proxy=0,25 gain +12,6%,
  waste 0,56; 0,75 gain +6,6%, waste 0,87; ≥1,0 gain **âm** (−3,6%) — ngân
  sách bị xé khỏi cây đầu để mọc cây con từ trunk sai. Trunk đúng prefix
  1,77/2,33 token ở mặc định, sụp còn 0,08 ở σ_proxy=1.
- **Chia ngân sách có vùng phẳng rộng**: split 0,25–0,75 cho +17,6–22,1%
  (đỉnh 0,5), split 0,125 còn +11,5%, 0,875 còn +11,2% — không cần chỉnh
  tinh, nhưng cả hai cực đều trả giá. Endpoint trong cây 58% số vòng ở mặc
  định; endpoint được chạm tới 63%.
- **Ngân sách càng lớn gain càng lớn trong mô phỏng**: +30,3% ở B=8,
  +22,9% B=16, +17,7% B=32, +24,8% B=64, +46,9% B=128 — cây trực tiếp bão
  hòa theo bề rộng (leaf rate 0,81 ở B=32: đa số vòng kết thúc vì chạm lá,
  đúng nút thắt PivotDraft nhắm tới), còn redraft biến ngân sách thừa thành
  độ sâu. Cảnh báo: acceptance tuyệt đối ở đây (3–6) thấp hơn bài báo
  (16,75–19,57) nhiều vì thế giới Markov entropy cao.
- **Prune-only bất ngờ mạnh về speedup**: cắt cây còn trunk + con trực tiếp
  giữ acceptance 3,460 (−0,2%) nhưng verify 32 → 19,2 node, speedup mô hình
  chi phí 2,085 cao nhất bảng — *nếu* verify node biên tốn chi phí thật
  (beta>0). Pruning không thêm độ dài, chỉ rẻ hơn; PivotDraft mua độ dài.
  Hai cơ chế bổ nhau chứ không thay nhau.
- **Duplicate prefix gần như miễn phí ở trunk ngắn**: không chia sẻ cache
  (redraft dựng lại trunk, ăn ngân sách tiếp nối) acceptance 4,079 so 4,084
  — trunk chỉ ~2,3 token và node tiếp nối biên ít giá trị. Rủi ro duplicate
  của bài báo chỉ cắn khi trunk dài (acceptance 16+ như bài báo) hoặc
  duplicate tính theo byte KV chứ không theo node.
- **Bề rộng đề xuất top_k quan trọng hơn cả pivot ở một số cấu hình**:
  direct tốt nhất ở top_k=3 (4,009, gần pivot top_k=8), pivot top_k=2 đạt
  5,675 (+51,5% so direct cùng top_k), top_k=16 gain pivot chỉ còn +3,1%.
  Cây cumulative-probability với top_k lớn phình bề rộng nông; phân bổ
  width/depth của drafter là biến bậc nhất, preview-redraft là cách sửa
  phân bổ đó sau khi đã thấy trunk.
- **Draft tệ thì gain co lại**: σ_draft 0,25 → +24,4%, 0,7 → +17,7%,
  1,5 → +13,6% (cây tiếp nối cũng do draft mọc). Giá preview: c_proxy mỗi
  bước proxy phải ≲0,1 forward target mới giữ lợi thế speedup (0,25 đã thua
  direct 1,603 so 1,778) — proxy FP8 phải thật rẻ so với BF16.
- **Đảo ngược số liệu bài báo**: acceptance/speedup hàm ý chi phí
  1,28–2,60 forward target mỗi vòng (cặp cực trị không rõ ghép cặp). Hơn
  cây trực tiếp 9,28–13,87% speedup nghĩa là overhead preview+redraft cộng
  cascading waste phải nhỏ hơn gain acceptance tương ứng — trong mô phỏng
  waste 37% số vòng vẫn thắng vì node tiếp nối rẻ hơn token verify được.

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 test
python3 benchmarks/bench_pivotdraft.py  # 10 bảng số liệu
```

## English summary

Simulation of PivotDraft (arXiv:2612.18073): an FP8 proxy previews a draft
tree, traces a provisional trunk to an in-tree or off-tree endpoint, and the
drafter redrafts a continuation subtree beyond the first tree before a
single exact verification pass. In a synthetic order-2 Markov world at a
fixed 32-node budget, pivot raises accepted length 3.468 → 4.084 (+17.7%)
with token match exactly 1.000 even under a terrible proxy. The failure
mode is a cliff: proxy noise σ≥1 makes the gain negative as continuation
subtrees grow from wrong trunks (waste → 1.0). The budget split has a wide
flat optimum (0.25–0.75), prune-only matches direct length at 40% fewer
verify nodes, duplicate-prefix cost is negligible for short trunks, and the
drafter's width allocation (top_k) can matter as much as the pivot itself.
