# OmniSub (Colab)

Đọc văn bản (TTS) và nhân bản giọng nói, chạy trên Google Colab (T4 GPU), dùng model [OmniVoice](https://github.com/k2-fsa/OmniVoice) (`k2-fsa/OmniVoice`, Apache-2.0).

## Cấu trúc repo

- `frontend/` — giao diện web
  - `index.html` — khung giao diện
  - `style.css` — toàn bộ CSS
  - `app.js` — toàn bộ logic JS (gọi API, ghi âm, phát lại...)
- `backend/` — server xử lý
  - `omnisub_server.py` — FastAPI server: TTS, thư viện giọng, lịch sử
  - `subtitle_sync.py` — tách dòng phụ đề, khớp thời gian, xuất `.srt`
  - `requirements.txt` — danh sách package cần cài
- `tests/` — test offline cho phần phụ đề (`python -m unittest discover -s tests -v`)
- `scripts/` — các bước chạy trong Colab, tách riêng để notebook gọn
  - `colab_utils.py` — tiện ích dùng chung (chạy lệnh, báo lỗi)
  - `install_deps.py` — cài apt + pip package
  - `download_model.py` — tải trước model OmniVoice
  - `start_omnisub_server.py` — khởi động uvicorn, theo dõi health
- `.github/workflows/` — kiểm tra tự động khi commit (JSON notebook, cú pháp Python)
- `omnisub.ipynb` — notebook chạy trên Colab, chỉ đồng bộ code rồi gọi các script trên

Notebook không nhúng code app — mọi logic nằm trên GitHub, notebook chỉ `git clone`/`git pull` code mới nhất về rồi gọi.

## Cách chạy

1. Mở `omnisub.ipynb` bằng Google Colab.
2. `Runtime → Change runtime type → T4 GPU`.
3. Chạy các cell theo thứ tự từ trên xuống (hoặc `Runtime → Run all`).
4. Cell 2 có form để chỉnh `GITHUB_USER` / `GITHUB_REPO` / `GITHUB_BRANCH` nếu bạn dùng bản fork riêng.
5. Cell 4 (mount Google Drive) là tuỳ chọn — bật lên nếu muốn giữ giọng nói + cache model qua các phiên sau. Mỗi phiên chạy mới, Google sẽ hỏi quyền truy cập Drive lại — đây là giới hạn bảo mật của Colab, không có cách bỏ qua.
6. Cell 7 mở giao diện web.

## Xuất phụ đề .srt

Ở tab "Đọc văn bản", tick **Xuất phụ đề .srt**, chọn khung hình và ngôn ngữ rồi bấm tạo giọng. Khi xong sẽ có thêm nút tải `.srt` (cùng tên với file `.wav`) ở thanh phát và mục Lịch sử.

- **Khung hình**: ngang 16:9 (tối đa 42 ký tự/dòng, 2 dòng) hoặc dọc 9:16 (28 ký tự/dòng, 2 dòng).
- **Ngôn ngữ**: tự nhận diện (tiếng Việt nếu văn bản có chữ cái đặc trưng tiếng Việt, ngược lại tiếng Anh), hoặc chọn tay `vi` / `en`.
- **Cách làm**: model TTS chỉ trả về waveform nên mốc thời gian được lấy từ audio cuối cùng bằng Whisper (đã tải sẵn cùng model, không tốn thêm VRAM), rồi khớp với kịch bản gốc — chữ trong SRT luôn là kịch bản của bạn (đúng dấu, số, tên riêng), Whisper chỉ cung cấp thời gian.
- **Chế độ ước lượng**: nếu Whisper nhận ra quá ít từ khớp với kịch bản (<60%), thời gian được ước lượng theo khoảng lặng và độ dài câu; giao diện sẽ báo để bạn kiểm tra lại.
- Lỗi ở bước phụ đề không làm mất file audio.
- Mã nằm ở `backend/subtitle_sync.py`; test offline: `python -m unittest discover -s tests -v`.

## Bảo mật

Giao diện được bảo vệ bằng mật khẩu qua header `X-Omnisub-Key`. Đặt mật khẩu trong Colab Secrets với tên `OMNISUB_SECRET`. Trình duyệt sẽ hỏi mật khẩu 1 lần đầu rồi lưu lại (`localStorage`) cho các lần mở sau.

## Xử lý sự cố

Xem mục "Xử lý sự cố" ở cuối `omnisub.ipynb`.

## Giấy phép

Xem [LICENSE](LICENSE). Model OmniVoice thuộc giấy phép Apache-2.0 riêng — xem [repo gốc](https://github.com/k2-fsa/OmniVoice).
