#!/usr/bin/env bash
# TensorRT 真机冒烟：场景 (a) fp16 构建  (b) onnx_qdq_ptq -> 显式 QDQ int8 构建  (c) tensorrt_ptq。
# 用法: QS_URL=http://localhost:8000 QS_API_TOKEN=xxx scripts/smoke_tensorrt.sh
# 幂等：每次生成新的临时目录（QS_SMOKE_DIR 可指定）；模型/校准集按内容去重，重复运行安全。
# 需要 curl 与 python3（含 onnx、numpy、Pillow）；有 jq 用 jq，没有用 python3 解析 JSON。
# 注意：本脚本从未在真实 GPU 上跑过；失败时请把输出与 docs/TENSORRT_TESTING.md 里列的材料一起贴回。
set -u
URL="${QS_URL:-http://localhost:8000}"
TOKEN="${QS_API_TOKEN:-}"
WAIT_S="${QS_SMOKE_WAIT:-1800}"
[ -n "$TOKEN" ] || { echo "请设置 QS_API_TOKEN"; exit 2; }
WORK="${QS_SMOKE_DIR:-$(mktemp -d)}"
mkdir -p "$WORK"
H=(-H "Authorization: Bearer $TOKEN")
FAILS=0

jp() { python3 -c "import sys,json; d=json.load(sys.stdin); print($1)"; }          # 任意 python 表达式
jf() { if command -v jq >/dev/null 2>&1; then jq -r ".$1 // empty"; else jp "d.get('$1') or ''"; fi; }  # 顶层字段
pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; FAILS=$((FAILS+1)); }

echo "== 工作目录: $WORK"
python3 - "$WORK" <<'PY' || { echo "生成测试数据失败（需要 onnx/numpy/Pillow）"; exit 2; }
import sys, zipfile, io, numpy as np, onnx
from onnx import helper, TensorProto, numpy_helper
from PIL import Image
w = sys.argv[1]
rng = np.random.default_rng(0)
W = numpy_helper.from_array((rng.normal(size=(8, 3, 3, 3)) * 0.2).astype("float32"), "W")
W2 = numpy_helper.from_array((rng.normal(size=(4, 8, 1, 1)) * 0.2).astype("float32"), "W2")
nodes = [helper.make_node("Conv", ["x", "W"], ["c"], name="conv1", pads=[1, 1, 1, 1]),
         helper.make_node("Relu", ["c"], ["r"], name="relu1"),
         helper.make_node("Conv", ["r", "W2"], ["y"], name="head")]
g = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 64, 64])],
                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 64, 64])], initializer=[W, W2])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, w + "/tiny.onnx")
with zipfile.ZipFile(w + "/calib.zip", "w") as z:
    for i in range(16):
        b = io.BytesIO(); Image.fromarray(rng.integers(0, 255, (80, 72, 3), dtype="uint8")).save(b, "PNG")
        z.writestr(f"img_{i:02d}.png", b.getvalue())
PY

req() { curl -s -S "${H[@]}" "$@"; }
wait_job() { # wait_job <id>  -> echoes final status
  local id="$1" end=$((SECONDS+WAIT_S)) st
  while [ $SECONDS -lt $end ]; do
    st=$(req "$URL/api/v1/jobs/$id" | jf status 2>/dev/null || true)
    case "$st" in succeeded|failed|cancelled) echo "$st"; return;; esac
    sleep 2
  done
  echo timeout
}
submit() { # submit <json body> -> job id
  req -H 'content-type: application/json' -d "$1" "$URL/api/v1/jobs" | jp 'd.get("id") or d' 2>/dev/null || true
}
step() { # step <name> <json body>
  local name="$1" id st
  id=$(submit "$2")
  if [ -z "$id" ] || [ ${#id} -gt 64 ]; then fail "$name: 提交失败: $id"; return 1; fi
  st=$(wait_job "$id")
  if [ "$st" = succeeded ]; then
    local arts; arts=$(req "$URL/api/v1/jobs/$id/artifacts" | jp '" ".join(a["name"] for a in d["artifacts"])')
    case "$arts" in *model.engine*) pass "$name (job $id; 产物: $arts)";; *) fail "$name: 缺少 model.engine (job $id; 产物: $arts)";; esac
    LAST_JOB="$id"; return 0
  fi
  fail "$name: 状态 $st (job $id)"
  req "$URL/api/v1/jobs/$id" | jp 'd.get("error")' || true
  echo "  --- 日志尾部 ---"; req "$URL/api/v1/jobs/$id/logs?tail=40" || true
  LAST_JOB="$id"; return 1
}

req "$URL/healthz" | grep -q . || { echo "服务不可达: $URL"; exit 2; }
echo "== capabilities.tensorrt"; req "$URL/api/v1/capabilities" | jp 'json.dumps(d["environment"]["tensorrt"], ensure_ascii=False, indent=1)' || true

MID=$(req -F "file=@$WORK/tiny.onnx" "$URL/api/v1/models" | jf model_id)
CID=$(req -F "file=@$WORK/calib.zip" "$URL/api/v1/calibration-sets" | jf calibration_id)
[ -n "$MID" ] && [ -n "$CID" ] || { echo "上传失败"; exit 2; }
echo "model=$MID calib=$CID"

# (a) fp16
step "(a) tensorrt_build fp16" "{\"type\":\"tensorrt_build\",\"model_id\":\"$MID\",\"options\":{\"precision\":\"fp16\"}}"

# (b) onnx_qdq_ptq -> 显式 QDQ -> int8 引擎
QID=$(submit "{\"type\":\"onnx_qdq_ptq\",\"model_id\":\"$MID\",\"calibration_id\":\"$CID\",\"options\":{\"target\":\"tensorrt\",\"input_shape\":[1,3,64,64]}}")
if [ "$(wait_job "$QID")" = succeeded ]; then
  req -o "$WORK/tiny_qdq.onnx" "$URL/api/v1/jobs/$QID/artifacts/model_qdq.onnx"
  QMID=$(req -F "file=@$WORK/tiny_qdq.onnx" "$URL/api/v1/models" | jf model_id)
  step "(b) tensorrt_build 显式 QDQ int8" "{\"type\":\"tensorrt_build\",\"model_id\":\"$QMID\",\"options\":{\"precision\":\"int8\"}}"
else
  fail "(b) onnx_qdq_ptq 预处理步骤失败 (job $QID)"
fi

# (c) 隐式 INT8 校准
step "(c) tensorrt_ptq" "{\"type\":\"tensorrt_ptq\",\"model_id\":\"$MID\",\"calibration_id\":\"$CID\",\"options\":{\"max_images\":16}}"

echo
if [ $FAILS -eq 0 ]; then echo "全部通过（该脚本只覆盖 a-c；d-f 见 docs/TENSORRT_TESTING.md）"; exit 0; fi
echo "$FAILS 个步骤失败：请按 docs/TENSORRT_TESTING.md「失败时贴回什么」收集材料"; exit 1
