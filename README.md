# Huy — thử setup Kaggle và GitHub

Đây là bộ thử phần setup môi trường, kiểm tra GPU và ghi phiên bản. Không tải dataset, không train, không đánh giá AP.

## Chuẩn bị repo

1. Tạo repository GitHub private tên `small-object-research`, chọn thêm README để có nhánh `main`.
2. Giải nén bộ demo trên máy. Trên GitHub chọn Add file → Upload files. Đưa nội dung bên trong thư mục demo lên gốc repo: `scripts/`, `notebooks/`, `requirements.txt`, `.gitignore`, `README.md`. Không upload nguyên file ZIP. Bật hiển thị file ẩn để chọn `.gitignore`.
3. Commit các file vào `main`. Đây là lần khởi tạo; công việc tiếp theo ở nhánh riêng.

## Chuẩn bị Kaggle

1. Tạo token GitHub cho chính chủ repo: Settings → Developer settings → Personal access tokens → Fine-grained tokens. Chọn repo này, Contents: Read and write, đặt hạn dùng.
2. Import notebook `notebooks/Huy_setup_Kaggle_GitHub.ipynb` vào Kaggle. Bật Internet và GPU.
3. Add-ons → Secrets: tạo `GITHUB_TOKEN`, dán token và cho notebook truy cập. Không gửi token cho người khác.
4. Thay REPO_URL, GITHUB_USER, GIT_EMAIL trong ô đầu. Giữ nhánh `huy/setup-environment`.
5. Chạy từng ô theo thứ tự. Không Run All vì cần xem diff trước khi push.

## Các bước bạn sẽ quan sát

| Bước | Kết quả |
|---|---|
| Xác thực, clone | Repo xuất hiện tại `/kaggle/working/huy-setup-project` |
| Setup | YOLOX được ghim commit cũ của baseline; giữ PyTorch có sẵn trên Kaggle |
| Kiểm tra | Model YOLOX-S, 8 lớp, input 800 tạo output `[1, 13125, 13]` |
| Sửa file | Ô số 5 tạo `notes/huy_setup.md` ngay trong repo trên Kaggle |
| Push | GitHub xuất hiện nhánh Huy chứa ghi chú và báo cáo môi trường |
| Pull Request | Trên GitHub chọn base `main`, compare `huy/setup-environment`, xem Files changed |

Sau lần đầu, đổi câu ghi chú ở ô 5 rồi chạy lại ô 5 và 6: bạn sẽ thấy một commit mới trên GitHub mà không cần setup hay tải dữ liệu lại.

## Phạm vi và lưu ý

- Đã kiểm tra cú pháp các file và ô notebook tại máy cá nhân. Chưa chạy GPU Kaggle; chưa có kết quả PASS thực tế.
- `requirements.txt` lấy danh sách thư viện từ notebook pilot. Phiên bản thực cài đặt được lưu bằng pip freeze; đây chưa phải môi trường khóa dependency hoàn chỉnh.
- Báo cáo ghi commit, trạng thái có thay đổi chưa commit, phiên bản Python/PyTorch/CUDA, GPU, driver và lệnh kiểm tra.
- Không tự merge và không tự công bố repo. Dataset/checkpoint không đưa vào Git.
- Token fine-grained trên đây dành cho chủ repo. Thành viên được mời vào repo cá nhân cần cách xác thực phù hợp với giới hạn collaborator của GitHub; không dùng chung token chủ repo.
- Sửa notebook đang mở không tự sửa file notebook trong repo. Chỉ các file được git add mới được push.
- Thí nghiệm này dùng checkout YOLOX riêng tại `/kaggle/working/huy-demo-YOLOX`, không sửa checkout baseline khác.
