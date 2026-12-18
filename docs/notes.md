# Ghi chú mô phỏng PivotDraft

Nguồn: arXiv:2612.18073 (nộp 11/12/2026), abstract đối chiếu trực tiếp
2026-12-18. Số liệu tác giả (acceptance 16,75–19,57; speedup 7,54–13,07×;
hơn cây trực tiếp 9,28–13,87%) chưa tự tái lập — mô phỏng chỉ kiểm cơ chế.

## Ánh xạ cơ chế → mô phỏng

- Cây draft đầu: best-first theo cumulative draft probability (DDTree),
  top_k con đề xuất mỗi node.
- Proxy preview: đi theo proxy argmax từ gốc; endpoint = lá trong cây hoặc
  token đầu tiên ngoài cây (node mới). Proxy = target logits + σ_proxy·nhiễu
  cố định theo ngữ cảnh (hướng nhiễu cố định, σ chỉ đổi độ lớn — quét σ là
  cùng một mô hình lệch dần).
- Redraft: mở cây con tiếp nối từ endpoint bằng draft, ngân sách
  split·B (endpoint ngoài cây tốn 1 node). `pivot_noshare`: trunk bị dựng
  lại, node trùng lặp ăn ngân sách tiếp nối (duplicate prefix).
- Verification: một lượt exact theo argmax target trên cây hợp nhất + bonus
  token. Exactness là định lý của construction, test khẳng định token-match
  1,000 kể cả σ_proxy=σ_draft=2.
- Prune-only: giữ trunk + con trực tiếp của node trên trunk, cắt sâu hơn;
  endpoint ngoài cây bị bỏ (pruning không redraft được).
- Mô hình chi phí: verify = 1 + beta·(nodes−1) forward target, preview
  c_proxy/bước, draft c_draft/node. Mặc định beta=0,01, c_proxy=0,05,
  c_draft=0,02 — các bảng 7–8 quét hai giá này vì kết luận speedup phụ
  thuộc chúng.

## Giới hạn

- Greedy only (bài báo có cả temperature-1 sampling); exactness ở sampling
  cần rejection sampling đúng chuẩn, chưa mô phỏng.
- Acceptance tuyệt đối thấp hơn bài báo nhiều (entropy Markov cao, trunk
  ~2 token so với acceptance 16+): duplicate-prefix và cascading ở trunk
  dài chưa được đo đúng thang; hướng v0.2.
- Proxy chỉ lệch bằng nhiễu Gaussian trên logits; FP8 thật lệch có cấu trúc
  (quantization theo kênh) và tương quan với draft.
- Một vòng redraft duy nhất; bài báo cũng một giai đoạn, nhưng pivot lặp
  (preview lại sau redraft) là biến thể đáng đo.

## Hướng v0.2

- Thế giới entropy thấp (temp/cluster scale) để trunk dài 8–16, đo lại
  duplicate + cascading đúng thang bài báo.
- Sampling temperature 1 với rejection sampling exact, đo KL/exactness.
- Pivot lặp hai giai đoạn và split thích ứng theo độ tự tin proxy.
- Proxy lệch có cấu trúc: lượng tử hoá logits theo lưới FP8 giả lập.
