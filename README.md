# muse2codex

Proxy Muse (qua **muse2api**) thành API kiểu Codex, để Codex / Hermes gọi được model Muse.

muse2api chỉ có `/v1/chat/completions` và `/v1/images/generations`, không có
Responses API và không có tool calling. Proxy này thêm 2 thứ đó bằng cách
mô phỏng tool calling trong text (giống cách aurorax-neo/chat2api làm cho
ChatGPT): đưa schema tool vào system prompt, bảo model trả về đúng 1 khối
JSON tool-call khi cần, rồi parse lại thành `tool_calls` chuẩn OpenAI.

## Endpoints

- `GET /` — hello
- `GET /v1/models` — danh sách model (`muse-spark`, `muse-image`, `muse-video`)
- `POST /v1/chat/completions` — OpenAI chat, hỗ trợ `tools` / `tool_choice`, `stream`
- `POST /v1/responses` — Codex Responses API, hỗ trợ `tools`, `stream`
  (trả `response.created` → `output_text.delta` → `response.completed`)

Model mapping: `auto`, `gpt-*`, `codex`, ... → `muse-spark`.
`muse-image` / `muse-video` giữ nguyên.

## Chạy

```bash
export MUSE2API_KEY="<key trong C:\muse2api\.env trên VPS>"
export MUSE2API_BASE_URL="http://100.117.102.5:18610/v1"  # Tailscale, khi chạy trên VPS / tailnet
export API_KEY="sk-muse2codex-test"
python server.py  # port 8000, hoặc $PORT
```

Test:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-muse2codex-test" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"ping"}],"stream":false}'

curl http://localhost:8000/v1/responses \
  -H "Authorization: Bearer sk-muse2codex-test" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","input":"Thời tiết ở Hà Nội thế nào?","tools":[{"type":"function","name":"get_weather","description":"Lấy thời tiết","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]}'
```

## Deploy Render

Repo này có sẵn `Dockerfile` + `render.yaml` (Docker, Free, Oregon).
Trong Render dashboard, đặt 3 biến môi trường:

- `API_KEY=sk-muse2codex-test`
- `MUSE2API_BASE_URL=<URL công khai của muse2api>`
- `MUSE2API_KEY=<key muse2api>` — đặt trong dashboard, **không commit vào repo**

## Giới hạn quan trọng — đọc trước khi deploy Render

Render **không vào được Tailscale**, nên nó không gọi được
`http://100.117.102.5:18610` trên VPS. Muốn Render gọi được muse2api thì
`MUSE2API_BASE_URL` phải là URL công khai, hiện tại là quick tunnel
Cloudflare `https://earthquake-regulatory-sole-name.trycloudflare.com/v1`.

Quick tunnel có 2 vấn đề: URL đổi mỗi lần cloudflared khởi động lại, và
Cloudflare hay chặn IP datacenter (Render) bằng bot wall — đã từng chặn
curl từ máy Muse. Đường chạy ổn định nhất là chạy proxy này **ngay trên
VPS** (cùng máy với muse2api, dùng `http://localhost:18610/v1`), rồi
expose proxy qua Cloudflare Tunnel cố định (named tunnel) thay vì Render.
