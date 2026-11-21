# Bàn giao baseline YOLOX-S + SimOTA — Huy

## Notebook và checkpoint
- Output version hoàn thành 100 epoch: https://www.kaggle.com/code/cnghuy006/huy-simota-baseline?scriptVersionId=371926698
- Thư mục checkpoint: outputs/huy_finetune_train_42/
- Chính: epoch_100.pth, dùng trọng số trong key `ema`.
- Tham khảo: best_val.pth, epoch 60 có AP validation tốt nhất.
- Không cần train lại để đánh giá/chẩn đoán.

## Cấu hình
- YOLOX-S + SimOTA, stride {8,16,32}.
- Pretrained COCO, fine-tune AI-TOD-v2.
- Seed 42, input 800×800, batch 4, 100 epoch.
- Code: scripts/huy_baseline.py
- Config: configs/huy_simota_v3.json
- Ảnh chẩn đoán: notes/huy/diagnostic_train_ids.json

## Kết quả validation
| Checkpoint | AP | AP50 | AP75 |
|---|---:|---:|---:|
| Epoch 100 — chính | 22.871 | 48.968 | 17.324 |
| Epoch 60 — tham khảo | 23.912 | 52.904 | 17.596 |

AP dùng custom COCO evaluation trên clean validation,
chưa xác nhận tương đương benchmark AI-TOD-v2 chính thức.
Log, loss, bảng AP theo kích thước và metadata nằm trong Output Kaggle.
