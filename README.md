# BÀI TẬP TỐI ƯU HÓA: VRPTW BẰNG THUẬT TOÁN TIẾN HÓA (GA vs DPSO)

Gói mã nguồn giải bài toán định tuyến xe giao hàng có ràng buộc tải trọng và khung thời gian (VRPTW, NP-hard) bằng 2 thuật toán tiến hóa cùng viết bằng Python:
1. **Genetic Algorithm (GA)**: giant tour + Greedy Split, Tournament Selection, Order Crossover (OX), Swap/Inversion Mutation, Elitism.
2. **Discrete PSO (DPSO)**: vị trí là hoán vị khách hàng, vận tốc là chuỗi hoán đổi (Swap Sequence):
   `V(t+1) = w⊗V(t) ⊕ c1⊗(Pbest ⊖ X) ⊕ c2⊗(Gbest ⊖ X)`, `X(t+1) = X(t) + V(t+1)`.

Hàm mục tiêu: `F = Distance + 100·CapExcess + 50·Lateness + 200·ExtraVehicles`.

## 1. Cài đặt môi trường
```bash
pip install -r requirements.txt   # numpy, scipy, matplotlib
```

## 2. Hướng dẫn chạy
### Chạy toàn bộ test cases và so sánh kết quả (kèm biểu đồ trong `results/`):
```bash
python benchmark_all.py
```
### Chạy một test case:
```bash
python vrptw_solver.py testcases/vrptw_sample1.txt --gens 100 --pop 60 --seed 42 --runs 10 --plot
```
Với `--plot`, ngoài biểu đồ hội tụ + lộ trình của 1 lần chạy, chương trình còn chạy `--runs` lần độc lập (seed khác nhau) và vẽ thêm **biểu đồ hội tụ trung bình ± độ lệch chuẩn** (`results/*_avg_convergence.png`) cùng boxplot fitness cuối để kiểm tra thuật toán có hội tụ ổn định hay không.

## 3. Định dạng file test
```
N K Q
x y demand ready due service     <- depot (demand = 0, service = 0)
x y demand ready due service     <- khách hàng 1
...                              <- khách hàng N
```
Tốc độ xe = 1, thời gian di chuyển bằng khoảng cách Euclid.

## 4. Test cases
| File | Số khách | Số xe tối đa K | Tải trọng Q |
|---|---|---|---|
| vrptw_sample1.txt | 12 | 5 | 50 |
| vrptw_sample2.txt | 8 | 3 | 40 |
| vrptw_sample3.txt | 15 | 5 | 50 |
| vrptw_sample4.txt | 20 | 6 | 60 |

## 5. Thực nghiệm phục vụ báo cáo
```bash
python experiments.py
```
Chạy baseline (Nearest Neighbor, Random Search), 30 lần chạy độc lập, kiểm định Wilcoxon, độ nhạy tham số, khả năng mở rộng (N = 10..50) và ảnh hưởng số thế hệ; kết quả lưu ở `results/experiments.json` (mất khoảng 10-15 phút trên 1 lõi CPU). Hình dùng trong báo cáo nằm ở `report_figures/`.

## 6. Kiểm thử tự động (28 test)
```bash
python -m unittest discover -s tests -v
```
Kiểm tra: đọc dữ liệu và báo lỗi (file rỗng, thiếu/thừa số, nhu cầu > Q, e > l), OX và đột biến luôn cho hoán vị hợp lệ (kèm ví dụ OX trong báo cáo), swap sequence (ví dụ trong báo cáo và 500 cặp ngẫu nhiên), `c ⊗ V`, bộ giải mã Greedy Split (mỗi khách đúng một lần, tải <= Q), các phép phạt tính tay (trễ giờ, vượt tải, vượt số xe), tính tất định theo seed, lịch sử hội tụ không tăng.

## 7. Kiểm chứng hàm phạt (K6)
```bash
python experiments_penalty.py
```
- (A) Bài toán có khách không thể đến kịp (khung giờ [20, 50], đi thẳng từ kho mất 53,85): GA và DPSO đều đưa mức trễ về đúng mức tối thiểu 3,85 ở cả 30 lần chạy.
- (B) So sánh bộ giải mã `greedy` (kiểm tra khung giờ khi chia tuyến) với `capacity` (chỉ cắt theo tải, khung giờ chỉ được xử lý qua hàm phạt). Kết quả lưu ở `results/penalty_experiment.json`.

Chạy một test với bộ giải mã yếu: `python vrptw_solver.py testcases/vrptw_sample1.txt --decoder capacity`

## 8. Dữ liệu benchmark Solomon
`vrptw_solver.py` tự nhận dạng file định dạng Solomon (có từ khóa `CUSTOMER`). Có thể giới hạn số khách:
```bash
python vrptw_solver.py duong_dan/R101.txt --limit 25
```
`examples/solomon_mini.txt` chỉ là file **tự tạo** theo định dạng Solomon để kiểm tra bộ đọc, không phải benchmark thật. File benchmark thật cần tải về riêng.

## 9. Kiểm tra dữ liệu đầu vào
Dữ liệu sai (file rỗng, thiếu hoặc thừa số, nhu cầu một khách > Q, giờ mở > giờ đóng) làm chương trình dừng với thông báo `LỖI DỮ LIỆU: ...`. Khách không thể đến kịp dù đi thẳng từ kho chỉ bị cảnh báo.

## 10. Bộ bài toán sinh theo phong cách Solomon (K7)
```bash
python gen_solomon_style.py          # sinh lại 6 file trong benchmarks/ (SR25, SC25, SRC25, SR50, SC50, SRC50)
python experiments_solomon.py        # NN, Random Search, GA, DPSO; 15 lần chạy, quần thể 100, 200 thế hệ (mất khoảng 8 phút)
python vrptw_solver.py benchmarks/SR25.txt --gens 200 --pop 100
```
**Lưu ý:** đây là dữ liệu **tự sinh** theo mô tả của Solomon (R = ngẫu nhiên, C = cụm, RC = pha trộn; tải 200; khung giờ dựng quanh một kế hoạch tham chiếu khả thi), **không phải** R101/C101 thật, nên không so được với giá trị đã công bố. Mỗi bài có file `.ref.json` chứa kế hoạch tham chiếu; quãng đường của kế hoạch này là một cận trên của nghiệm tối ưu. Kết quả lưu ở `results/solomon_style_experiment.json`.
