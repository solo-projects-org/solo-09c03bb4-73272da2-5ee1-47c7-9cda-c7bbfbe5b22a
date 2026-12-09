#!/usr/bin/env bash
# 发送固定种子的 64 类 / 8192 类大词表核对请求（两份请求共享相同有效特征、
# 切块与转写，含跨块重字与块尾补齐），打印核对结论与后验缓冲峰值。
#
# 用法：
#   docker compose up --build          # 另一个终端
#   ./examples/send_large_vocab.sh
# 或：BASE_URL=http://127.0.0.1:8000 ./examples/send_large_vocab.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

for V in 64 8192; do
  REQ="${SCRIPT_DIR}/large_vocab_v${V}.json"
  echo "==> POST ${BASE_URL}/verify  (V=${V})  ${REQ}"
  curl -sS -X POST "${BASE_URL}/verify" \
    -H 'Content-Type: application/json' \
    --data-binary "@${REQ}" \
    | python3 -c '
import json, sys
r = json.load(sys.stdin)
if not r.get("legal_alignment"):
    print("  legal_alignment: False  reason:", r.get("reason")); sys.exit(1)
c = r["comparison"]; a = r["alignment"]; s = r["request_summary"]
err = c["max_abs_error_overall"]; loss = r["loss"]["chunked_sum"]
print("  legal_alignment:", r["legal_alignment"], " passed:", c["passed"],
      " max_abs_error:", format(err, ".3e"), " loss:", format(loss, ".9f"))
print("  V:", s["vocab_size"], " T:", s["total_valid_frames"],
      " targets:", s["targets"], " M(去重标签列):", a["sparse_unique_label_columns_peak"])
print("  posterior_backend:", a["posterior_backend"],
      " posterior_buffer_peak_bytes:", a["posterior_buffer_peak_bytes"],
      " depends_on_vocab:", a["posterior_buffer_depends_on_vocab"])
print("  alignment_state_peak_bytes:", a["alignment_state_peak_bytes"],
      " phase_b_gradient_seconds:", format(a["phase_b_gradient_seconds"], ".6f"))
'
done
