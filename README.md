# saeltf-lab

Mô phỏng đồ chơi của **Executable annotations of SAE features**
([arXiv:2612.29416](https://arxiv.org/abs/2612.29416), nộp 17/12/2026):
feature SAE kích hoạt ở prevalence ~1e-4 nhưng mô tả bằng ngôn ngữ tự nhiên
của chúng được chấm bằng balanced accuracy; chấm lại ở prevalence tự nhiên,
mô tả sụp xuống F1 0,01–0,05 và mô tả khái niệm phổ biến hơn feature
40–200×. Bài báo thay mô tả bằng detector thực thi được — hàm ngưỡng tuyến
tính đơn điệu (monotone LTF) trên literal (offset, token) — cao hơn ~5–24× ở
prevalence tự nhiên. Số liệu trên là của tác giả công bố, chưa tự tái lập;
repo này kiểm chứng cơ chế bằng mô hình tổng hợp có ground truth.

## Mô hình

- Từ vựng Zipf 512 token, ngữ cảnh ±4. Feature là một *khái niệm* Boolean ẩn
  trên literal (offset, token): hội / tuyển / ngưỡng k-of-n / phủ định / XOR /
  chồng chập (OR của nhiều hội). Khi khái niệm hiện diện (prevalence kiểm
  soát được, mặc định 1e-4), mỗi literal của nó xuất hiện với xác suất
  q = 0,7 — literal là bằng chứng, không phải định nghĩa. Detector Bayes tối
  ưu của mô hình sinh này đúng là một LTF với trọng số log-tỉ-lệ-khả-năng.
- **Mô tả (description)**: luật bị *mở rộng* — bỏ literal (giữ 1/2/3) hoặc
  khái quát token thành category — mô hình hoá mô tả LLM đọc thì đúng nhưng
  chỉ khái niệm rộng hơn feature.
- **LTF**: logistic SGD trên literal (offset, token), chiếu trọng số ≥ 0
  (đơn điệu), ngưỡng chỉnh theo F1 ở prevalence tự nhiên ước lượng từ
  recall/FPR trên tập cân bằng. Đối chứng: Bayes oracle, LTF tự do
  (không đơn điệu), literal đơn tốt nhất.
- Recall/FPR đo trên tập held-out 4.000 dương / 100.000 âm (FPR phải phân
  giải được dưới prevalence 1e-4), F1 prevalence tự nhiên tính chính xác từ
  hai tỉ lệ đó.

## Phát hiện chính (benchmark 15 bảng, ~2 phút)

- **Balanced accuracy xếp hạng ngược F1 tự nhiên.** Mô tả giữ-1-literal:
  balanced acc 0,849 (cao nhất trong các mô tả) nhưng F1@1e-4 = 0,010,
  prevalence dự đoán gấp 133× feature — đúng thang bài báo (F1 0,01–0,05,
  40–200×). Giữ 2 literal balanced acc tụt 0,749 mà F1 tăng 0,453; giữ đủ 3
  balanced acc 0,672, F1 0,512. LTF học được F1 0,613, sát trần Bayes 0,613
  — gấp ~59× mô tả giữ-1. Ở prevalence 0,01 mọi detector đều "ổn"
  (mô tả giữ-1 F1 0,467): sụp đổ là hiện tượng của prevalence, không phải
  của chất lượng mô tả theo nghĩa cân bằng.
- **Ngưỡng là nơi sụp đổ thứ hai.** Cùng một LTF, chỉnh ngưỡng theo balanced
  accuracy *hoặc* balanced F1 trên tập cân bằng cho F1@1e-4 = 0,009
  (recall 0,979, FPR 2,2e-2) dù balanced acc 0,979; ngưỡng mặc định 0 cho
  0,339; chỉnh theo F1 prevalence tự nhiên cho 0,636. Chú thích thực thi mà
  chỉnh ngưỡng cân bằng thì thua cả mô tả rộng.
- **Rất ít mẫu dương đã đủ, mẫu âm bão hoà sớm.** 5 mẫu dương: F1 0,52;
  10 mẫu: 0,66; từ 25–2.000 mẫu dao động 0,60–0,70 quanh trần Bayes (một
  seed mỗi ô). Mẫu âm 100 → 50.000 chỉ cải thiện 0,59 → 0,67. Huấn luyện
  trên dòng prevalence tự nhiên (218 dương trong 200k) F1 0,62, oversample
  cùng 218 dương lên tập cân bằng 0,67; pos_weight lớn làm hại (0,49 ở
  100×).
- **Nhiễu nhãn là trần cứng.** Nhãn feature lật với xác suất η: η=0,01 F1
  0,61 → 0,54; η=0,05 → 0,49; η=0,1 → 0,18; η=0,3 → 0,004. Annotation
  không thể sạch hơn feature nó chú thích.
- **Đơn điệu không tốn gì trong đồ chơi này — nó là regularization.** Khái
  niệm phủ định/XOR: LTF đơn điệu bằng hoặc hơn LTF tự do ở mọi ô
  (A∧¬B: 0,054 vs 0,049; XOR: 0,025 vs 0,017; A∧B∧¬C: 0,434 vs 0,425) vì
  bằng chứng phủ định yếu (token vắng mặt gần như không thông tin khi token
  hiếm) còn trọng số âm tự do chỉ khớp nhiễu. Nhưng cả hai đều tệ khi khái
  niệm chỉ có 2 literal phổ biến — không detector nào cứu được bằng chứng
  yếu.
- **Chồng chập (polysemantic)**: OR của 1→4 hội, mô tả một nhóm recall
  0,34 → 0,08, F1 0,50 → 0,14; LTF giữ F1 0,53–0,69. Khái niệm đa ngôn ngữ
  (1 trong 3 token + ngữ cảnh): LTF 0,493 vs mô tả một ngôn ngữ 0,008.
  Boilerplate 8 literal: LTF 0,948 vs mô tả giữ-2 0,433.
- **Cửa sổ ngữ cảnh hẹp hơn khái niệm**: literal ở offset −6, LTF ±1 vẫn
  F1 0,617 (hai literal còn lại đủ), ±6 lên 0,673, ±8 tụt 0,590 — offset
  thừa thêm literal giả. Từ vựng 128 → 8.192 (literal 1.152 → 73.728)
  F1 không sụp (0,45 → 0,66, một phần vì token khái niệm hiếm đi khi chuẩn
  hoá Zipf đổi) nhưng số trọng số > 0,1 tăng 136 → 198: annotation phình
  theo từ vựng dù chất lượng giữ.
- **Nền tương quan theo chủ đề phá mọi thứ.** Boost tần suất token khái niệm
  trong nền ×3/×10/×30/×100: F1 LTF 0,61 → 0,24 → 0,027 → 0,006 → 0,002.
  Dưới shift ×30, chỉnh lại ngưỡng khôi phục 0,055, huấn luyện lại 0,047 —
  cả hai xa trần sạch vì tỉ lệ khái niệm nền (1,15e-3) đã vượt prevalence
  feature: khi ngữ cảnh "trông giống khái niệm" phổ biến hơn khái niệm,
  không annotation nào phân biệt được.
- **Đo F1 ở 1e-4 tự nó đắt.** Dòng eval 100k token (10 dương kỳ vọng) cho
  độ lệch tương đối ±20% trên F1 của mô tả; 1M token ±6%; 10M ±2%. Chấm
  annotation ở prevalence tự nhiên cần dòng held-out cỡ chục triệu token
  mới phân biệt được các detector gần nhau — chi phí đánh giá là một phần
  của phương pháp, không phải chi tiết phụ.

## Chạy

```bash
python3 -m unittest discover -s tests        # 18 test
python3 benchmarks/bench_saeltf.py           # 15 bảng, ~2 phút
```

Thuần thư viện chuẩn, không phụ thuộc ngoài.

## English summary

Toy simulation of executable SAE-feature annotations (arXiv:2612.29416). A
rare Boolean concept (prevalence 1e-4) emits its (offset, token) literals
with probability q=0.7 over a Zipf background, so the Bayes-optimal detector
is exactly a linear threshold function. Broadened "description" detectors
score the best balanced accuracy (0.85) yet collapse to F1 0.010 at natural
prevalence, naming a concept 133x more prevalent than the feature; a learned
monotone LTF reaches F1 0.61, matching the Bayes ceiling. Tuning the LTF
threshold by balanced accuracy/F1 collapses it back to 0.009 — threshold
objective, not just detector form, decides natural-prevalence quality. Five
positive examples already give F1 0.52; label noise, topic-correlated
backgrounds, and superposition are the hard ceilings; measuring F1 at 1e-4
needs ~10M held-out tokens for ±2% relative error.
