# Small Object Research — hướng dẫn làm việc nhóm trên Kaggle

Repo chung: https://github.com/dchwy/small-object-research

GitHub lưu code và lịch sử thay đổi. Mỗi người dùng Kaggle riêng để sửa và chạy code, sau đó push nhánh của mình lên GitHub. Không cần GPU trên máy cá nhân và không cần push trước mỗi lần chạy thử.

## 1. Trạng thái phần setup

| Hạng mục | Trạng thái |
|---|---|
| Repo chung và luồng Kaggle → GitHub | Đã chạy, push main thành công tại commit e795f56 |
| Setup thư viện và ghim YOLOX | Đã chạy thành công |
| Kiểm tra GPU | Tesla T4, 14,56 GiB |
| Kiểm tra model | YOLOX-S, 8 lớp, input 800; output [1, 13125, 13], PASS |
| Môi trường lần chạy | Python 3.13.16; torch 2.11.0+cu130; CUDA runtime 13.0 |
| Ghi phiên bản và lệnh chạy | reports/environment.json, pip-freeze.txt, nvidia-smi.txt |
| Hướng dẫn bàn giao | README này và notebooks/Team_Kaggle.ipynb |

Đây là kiểm tra forward với trọng số ngẫu nhiên, chưa chứng minh training, dataset hay AP đúng. Train và phân tích là các bước tiếp theo, không nằm trong bước setup này.

YOLOX được ghim tại `6ddff4824372906469a7fae2dc3206c7aa4bbaee`. requirements.txt khóa 5 thư viện phụ theo lần chạy thành công. PyTorch/CUDA/Python vẫn do Kaggle cung cấp và phải được ghi lại mỗi phiên; đây chưa phải môi trường tái lập hoàn toàn bằng container. Không cài toàn bộ pip-freeze.txt vì file này là bản ghi toàn bộ môi trường Kaggle.

## 2. Chuẩn bị quyền truy cập một lần

1. GitHub repo → Settings → Collaborators → mời tài khoản từng bạn.
2. Các bạn nhận lời mời. Không dùng chung tài khoản hoặc token.
3. Thống nhất mỗi phần việc một nhánh: linh/data-check, huy/training, phuong/assignment, ngoc/evaluation.
4. main lưu code đã thống nhất. Lần setup đầu Huy đã push main; khi nhiều người làm, dùng Pull Request để ghép nhánh.

## 3. Mỗi thành viên chuẩn bị Kaggle

1. Tải `notebooks/Team_Kaggle.ipynb` từ repo (Download raw file), tạo notebook Kaggle rồi File → Import Notebook.
2. Bật Internet. Bật GPU khi chạy kiểm tra model/training; tác vụ thống kê dữ liệu có thể chạy CPU.
3. Tạo token GitHub của chính mình. Chủ repo có thể dùng fine-grained token chỉ chọn repo này, Contents: Read and write. Với thành viên collaborator của repo cá nhân, GitHub hiện hạn chế fine-grained token: dùng personal access token classic với scope repo cho repo private, đặt ngày hết hạn. Classic có phạm vi rộng hơn; chỉ lưu trong Secrets.
4. Kaggle → Add-ons → Secrets → thêm GITHUB_TOKEN, dán token, cho notebook truy cập. Không dán token vào code, URL, output hoặc chat.
5. Điền USER, EMAIL, BRANCH trong ô đầu notebook. REPO_URL giữ địa chỉ repo chung.
6. Chạy từng ô. Ô xác thực và clone/setup chỉ cần chạy lúc bắt đầu phiên. Không dùng Run All vì có ô commit/push cần xem trước.

Nguồn: [GitHub token và giới hạn collaborator](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens), [Kaggle Secrets](https://github.com/Kaggle/docker-python/blob/main/patches/kaggle_secrets.py).

## 4. Tổ chức file và dữ liệu

| Vị trí | Nội dung |
|---|---|
| /kaggle/working/team-project | Repo nhóm, sửa code ở đây |
| /kaggle/working/huy-demo-YOLOX | Code upstream YOLOX riêng, không tự được push theo repo nhóm |
| /kaggle/input | Dataset gắn qua Add Input, chỉ đọc |
| /kaggle/working/data | Dữ liệu đã chuẩn bị/giải nén nếu cần, nằm ngoài repo |
| /kaggle/working/outputs | Checkpoint và output lớn, nằm ngoài repo |
| scripts/ | Script setup và các tác vụ của nhóm |
| reports/ | Báo cáo setup ban đầu của Huy, giữ làm mốc |
| notes/<tên>/ | Ghi chú và báo cáo nhỏ của từng người |

Nếu cần sửa YOLOX, phải lưu thay đổi thành module/adapter hoặc patch trong repo nhóm và ghi cách áp dụng. Sửa file ở checkout YOLOX riêng rồi push repo nhóm sẽ KHÔNG mang thay đổi đó lên GitHub.

### Chạy notebook của Linh để chuẩn bị AI-TOD-v2

Mỗi thành viên chạy [notebook của Linh](notebooks/cv_setup.ipynb) một lần trong phiên Kaggle cá nhân để tạo nhãn COCO sạch và liên kết tới ảnh gốc. Có thể dùng CPU cho bước này.

1. Trong bản `Team_Kaggle.ipynb` của mình, bật **Internet**, chọn **Add Input** và gắn [dataset AI-TOD-v2 của nhóm](https://www.kaggle.com/datasets/amongus1504/tod-aitodv2-full). Notebook đọc hai thư mục `images/` và `annotations/` dưới `/kaggle/input/datasets/amongus1504/tod-aitodv2-full/`.
2. Chạy các ô xác thực GitHub và clone/chọn nhánh cá nhân trong notebook nhóm. Nếu nhánh được tạo trước khi phần của Linh được merge, lưu các thay đổi đang làm rồi chạy `git("fetch", "origin")` và `git("merge", "origin/main")` như mục 7.
3. Thêm một ô code trong **cùng notebook Kaggle** rồi chạy:

   ```python
   %run /kaggle/working/team-project/notebooks/cv_setup.ipynb
   ```

4. Khi ô chạy xong, xem dòng `Raw GT ... | Clean COCO GT ... | YOLOX loader GT ...`. Với dữ liệu Linh đã kiểm tra, train có **301.534 nhãn gốc**, **301.494 nhãn sạch** và loader đọc được **301.494 nhãn**. Có thể đối chiếu với [báo cáo lần chạy của Linh](outputs/aitodv2_setup/setup_summary.json). Nếu lỗi ngay lúc mở JSON gốc, kiểm tra lại dataset và đường dẫn ở bước 1.

Trong các ô train hoặc phân tích tiếp theo, dùng `/kaggle/working/aitodv2_yolox_data` làm thư mục dữ liệu. Notebook đã chuẩn bị:

- `images/` chứa liên kết đến ảnh gốc đã gắn qua Add Input.
- `annotations/aitodv2_train.json`, `annotations/aitodv2_val.json` và `annotations/aitodv2_test.json` chứa nhãn sau khi xử lý bbox.
- Báo cáo kiểm tra và hình minh họa của phiên hiện tại nằm riêng tại `/kaggle/working/aitodv2_setup/`.

Có thể dùng lại các file này cho nhiều lần chạy model trong cùng phiên. Khi chuyển sang phiên Kaggle mới, nếu thư mục làm việc đã mất thì chạy lại các bước trên.

## 5. Viết và chạy code ngay trên Kaggle

Sau khi clone và chuyển vào thư mục repo, tạo ô sau (ví dụ Linh):

```python
%%writefile scripts/linh_check_data.py
def main():
    print("Linh đang kiểm tra dữ liệu")

if __name__ == "__main__":
    main()
```

Chạy bằng ô riêng:

```python
!python scripts/linh_check_data.py
```

Sửa ô viết file rồi chạy lại hai ô này là đủ. %%writefile ghi đè toàn bộ file, nên khi sửa file có sẵn phải đọc nội dung trước, không dán ví dụ này lên file quan trọng.

Không phải cài lại thư viện, clone lại repo hay giải nén dữ liệu sau mỗi lần sửa. Phiên mới mất file tạm thì mới cần chuẩn bị lại. Nếu dùng import trong notebook, code có thể bị cache; gọi script bằng python như ví dụ sẽ chạy file mới trong tiến trình mới.

## 6. Lưu tiến độ và push

Trong notebook nhóm, cập nhật FILES_TO_COMMIT bằng đúng các file mình sửa, ví dụ:

```python
FILES_TO_COMMIT = ["scripts/linh_check_data.py", "notes/linh/progress.md"]
```

Chạy ô xem status/diff, kiểm tra chỉ có code và tài liệu cần lưu, rồi chạy ô commit/push. Không cần chờ hoàn thiện toàn bộ mới commit. Không dùng git add . khi chưa kiểm tra file dữ liệu, token và checkpoint.

Các ô notebook đang mở không tự nằm trong file .ipynb của repo. Muốn lưu chính notebook: Save Version trên Kaggle; nếu cần đưa vào GitHub thì export rồi cập nhật file tương ứng. File .py tạo bằng writefile nằm trong repo có thể push trực tiếp.

## 7. Ghép phần việc và lấy code của bạn khác

1. Push nhánh riêng.
2. Trên GitHub tạo Pull Request: base main, compare nhánh của mình.
3. Ghi chức năng, lệnh đã chạy, kết quả và hạn chế; nhờ một bạn xem Files changed.
4. Merge sau khi thống nhất. Không force-push để xử lý lỗi.
5. Trước khi nhận code mới, commit công việc hiện tại và dừng training đang chạy. Trong notebook gọi:

```python
git("fetch", "origin")
git("merge", "origin/main")
```

Lệnh này đưa code mới từ main vào nhánh hiện tại, không tải dataset. Nếu conflict, Git ghi tên file: mở file, thống nhất nội dung cần giữ, bỏ dấu conflict, git add file đó rồi git commit. Nếu chưa biết giải quyết, gửi lỗi và tên file cho nhóm, không xóa repo để làm lại.

## 8. Dừng phiên và tiếp tục ngày sau

- Push code trước khi kết thúc phiên; Save Version notebook. Checkpoint/log lớn phải lưu vào output của phiên Kaggle đã lưu hoặc kho lưu trữ riêng rồi kiểm tra truy cập lại được.
- Ngày sau mở notebook, chạy xác thực → clone/chọn nhánh cũ → setup → thêm dataset khi cần. Nhánh đã push vẫn còn trên GitHub.
- Token hết hạn: tạo token mới, thay Kaggle Secret, chạy lại ô xác thực.
- Không cập nhật code trong lúc một tác vụ train đang chạy; ghi commit vào mỗi kết quả thí nghiệm.

## 9. Các lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| Repository not found / 403 | Kiểm tra URL, lời mời collaborator, quyền token và tài khoản |
| Secret not found | Kiểm tra tên GITHUB_TOKEN và quyền notebook sử dụng |
| CUDA unavailable | Bật GPU; kiểm tra tài nguyên Kaggle được cấp |
| local changes khi checkout | Commit thay đổi trước khi chuyển nhánh; không reset để tránh mất code |
| Push rejected / non-fast-forward | Commit trước, fetch rồi merge origin/<nhánh của bạn>; giải conflict nếu có, sau đó push |
| Có dữ liệu nhưng vẫn giải nén lại | Tách ô chuẩn bị dữ liệu; chỉ giải nén khi dữ liệu đích chưa đủ |
| Import YOLOX lỗi | Chạy setup, đọc lỗi đầu tiên và ghi phiên bản; không tự nâng/hạ torch hàng loạt |

## 10. Lệnh kiểm tra setup đã dùng

```bash
python scripts/setup_environment.py
python scripts/check_environment.py
```

Notebook nhóm dùng tùy chọn --output-dir để báo cáo mới nằm trong notes/<tên>/environment, không ghi đè reports/ của Huy. Một bạn mới chạy lại thành công sẽ là bằng chứng bàn giao môi trường; hiện chỉ có bằng chứng GPU của Huy, chưa có lượt chạy thực của thành viên khác.
