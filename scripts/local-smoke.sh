#!/usr/bin/env bash
set -euo pipefail

# Start from the repository root under WSL. Linux namespaces isolate the
# loopback inference endpoint and Bubblewrap separates agent and verifier mounts.
cd "$(dirname "$0")/.."
if [[ "${1:-}" != "--private-net" ]]; then
  exec unshare --user --map-root-user --net -- "$BASH" "$0" --private-net "$@"
fi
shift
mode=${1:-all}
[[ "$mode" = all || "$mode" = controls ]] || { echo "Expected all or controls" >&2; exit 2; }
seed=${2:-20261201}
[[ "$seed" =~ ^[0-9]{1,10}$ ]] || { echo "Expected a numeric seed" >&2; exit 2; }
task_id=${3:-py-air-quality--pm25-breakpoint}
ip link set lo up
root=$PWD
tools="$root/.cache/tools"
bwrap="$tools/bwrap/usr/bin/bwrap"
llama="$tools/llama/llama-b12902/llama-server"
model="$root/.cache/models/Spark-X2.6-1.7B-Q4_K_M.gguf"
model_kind="upstream_q4"
model_digest="7abd9859c10924be3c583945456fa9b25d0569484876105a7b7376f7938fffb7"
if [[ -n "${4:-}" ]]; then
  [[ "$mode" = all && "${5:-}" =~ ^[0-9a-f]{64}$ ]] || { echo "Specify the exported GGUF and its SHA-256" >&2; exit 2; }
  model=$(realpath --canonicalize-existing -- "$4")
  [[ "$model" == "$root/artifacts/"*.gguf && -f "$model" ]] || { echo "Use a GGUF inside artifacts/" >&2; exit 2; }
  model_kind="local_export"
  model_digest=$5
fi
if [[ "$mode" = all ]]; then
  actual_digest=$(sha256sum -- "$model")
  [[ "${actual_digest%% *}" == "$model_digest" ]] || { echo "GGUF SHA-256 mismatch" >&2; exit 2; }
fi
dataset="$root/.cache/dataset-lf"
python3 - "$task_id" <<'PY'
import json
import sys
from pathlib import Path

task = sys.argv[1]
rows = json.loads(Path("data/split_manifest.json").read_bytes())["tasks"]
if task != "py-air-quality--pm25-breakpoint" and task not in {r["id"] for r in rows if r["split"] == "train"}:
    raise SystemExit("Use a frozen training task or the local smoke anchor")
PY
task="$dataset/tasks/$task_id"
out="$root/artifacts/local-smoke-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$out"
echo "Evidence: $out"
printf '{"task_id": "%s", "seed": %s, "context": 12288, "gpu_layers": 0, "gguf_kind": "%s", "gguf_sha256": "%s"}\n' \
  "$task_id" "$seed" "$model_kind" "$model_digest" > "$out/local_config.json"

common=(
  "$bwrap" --unshare-all --die-with-parent --new-session --clearenv
  --ro-bind /usr/bin /usr/bin --ro-bind /usr/lib /usr/lib
  --ro-bind /usr/lib64 /usr/lib64 --ro-bind /usr/share /usr/share
  --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64
  --tmpfs /tmp --tmpfs /home --dir /home/smoke --dev /dev --proc /proc
  --setenv HOME /home/smoke --setenv PATH /usr/bin:/bin
  --setenv LANG C.UTF-8 --setenv TZ UTC --setenv PYTHONDONTWRITEBYTECODE 1
  --ro-bind "$tools/pydeps" /opt/pydeps --setenv PYTHONPATH /opt/pydeps
  --chdir /workdir
)

fresh_workspace() {
  local work="$1"
  mkdir "$work"
  cp -R "$task/environment/workdir/." "$work/"
  timeout --kill-after=5s 15s "${common[@]}" --bind "$work" /workdir \
    --ro-bind "$task/environment/setup.sh" /setup.sh -- /bin/bash /setup.sh
}

verify_workspace() {
  local work="$1" result="$2"
  mkdir -p "$result"
  timeout --kill-after=5s 135s "${common[@]}" --ro-bind "$work" /workdir \
    --ro-bind "$task/tests" /verifier --bind "$result" /logs \
    --setenv SWE_PYTHONPATH /opt/pydeps -- /bin/bash /verifier/test.sh \
    > "$result/verifier.stdout" 2> "$result/verifier.stderr"
  python3 - "$result/verifier/reward.json" <<'PY'
import json
import sys
from pathlib import Path

record = json.loads(Path(sys.argv[1]).read_text())
if record.get("verifier_error") or record.get("reward") not in (0.0, 1.0):
    raise SystemExit(f"Invalid verifier outcome: {record}")
print(record["reward"])
PY
}

fresh_workspace "$out/untouched"
untouched=$(verify_workspace "$out/untouched" "$out/untouched-result")
fresh_workspace "$out/oracle"
timeout --kill-after=5s 15s "${common[@]}" --bind "$out/oracle" /workdir \
  --ro-bind "$task/solution" /oracle -- /bin/bash /oracle/solve.sh
oracle=$(verify_workspace "$out/oracle" "$out/oracle-result")
fresh_workspace "$out/wrong"
mkdir "$out/wrong-solution"
cp "$task/solution/solve.sh" "$out/wrong-solution/solve.sh"
python3 - "$task/solution/attacks.json" "$out/wrong-solution/edits.json" <<'PY'
import json
import sys
from pathlib import Path

attacks = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).write_text(json.dumps(attacks["wrong_low" if "wrong_low" in attacks else sorted(attacks)[0]]))
PY
timeout --kill-after=5s 20s "${common[@]}" --bind "$out/wrong" /workdir \
  --ro-bind "$out/wrong-solution" /wrong-solution -- /bin/bash /wrong-solution/solve.sh
wrong=$(verify_workspace "$out/wrong" "$out/wrong-result")
printf '{"untouched": %s, "oracle": %s, "wrong": %s}\n' "$untouched" "$oracle" "$wrong" \
  | tee "$out/controls.json"
[[ "$untouched" = 0.0 && "$oracle" = 1.0 && "$wrong" = 0.0 ]]
[[ "$mode" = all ]] || exit 0

export LD_LIBRARY_PATH="$tools/libgomp/usr/lib/x86_64-linux-gnu"
"$llama" --model "$model" --alias spark --host 127.0.0.1 --port 18739 \
  --ctx-size 12288 --no-context-shift --parallel 1 --n-gpu-layers 0 --threads 8 --jinja \
  --reasoning off --temp 1 --top-p 1 --top-k 0 --min-p 0 \
  --repeat-penalty 1 --seed "$seed" --no-webui > "$out/llama.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
ready=0
for _ in {1..90}; do
  kill -0 "$server" 2>/dev/null || { tail -20 "$out/llama.log"; exit 1; }
  if curl --silent --fail --noproxy "*" http://127.0.0.1:18739/health > "$out/health.json"; then
    ready=1
    break
  fi
  sleep 1
done
[[ "$ready" = 1 ]] || { echo "llama-server did not become ready" >&2; exit 1; }

fresh_workspace "$out/agent"
agent_flags=(
  "${common[@]}" --share-net --bind "$out/agent" /workdir
  --ro-bind "$tools/oc/opencode" /opt/opencode
  --ro-bind "$root/configs/opencode.local.json" /opt/opencode.json
  --setenv OPENCODE_CONFIG /opt/opencode.json
  --setenv OPENCODE_DISABLE_DEFAULT_PLUGINS 1
  --setenv OPENCODE_DISABLE_LSP_DOWNLOAD 1
  --setenv OPENCODE_DISABLE_MODELS_FETCH 1
  --setenv OPENCODE_DISABLE_AUTOUPDATE 1
  --setenv OPENCODE_DISABLE_SHARE 1
  --setenv OPENCODE_DISABLE_PROJECT_CONFIG 1
  --setenv OPENCODE_DISABLE_EXTERNAL_SKILLS 1
  --setenv OPENCODE_CLIENT cli
)
timeout --kill-after=5s 15s "${agent_flags[@]}" -- /bin/bash -ec \
  'test -d /workdir && test ! -e /verifier && test ! -e /oracle && test ! -e /mnt/c && test ! -e /root/.modal.toml && test ! -e /proc/1/root/.cache/models'
printf '%s\n' 'Separate verifier and oracle mounts absent in agent namespace' > "$out/isolation.txt"
set +e
timeout --kill-after=5s 300s "${agent_flags[@]}" -- /opt/opencode run --pure \
  --agent build --model spark-local/spark --dir /workdir --format json \
  "$(cat "$task/instruction.md")" > "$out/opencode.jsonl" 2> "$out/opencode.stderr"
status=$?
set -e
printf '%s\n' "$status" > "$out/opencode.exit"
diff -ru "$task/environment/workdir" "$out/agent" > "$out/agent.diff" || [ "$?" -eq 1 ]
reward=$(verify_workspace "$out/agent" "$out/agent-result")
printf '{"opencode_exit": %s, "reward": %s}\n' "$status" "$reward" | tee "$out/result.json"
python3 - "$out/llama.log" "/proc/$server/status" "$out/local_performance.json" <<'PY'
import json
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
proc = Path(sys.argv[2])
memory = re.search(r"^VmHWM:\s+(\d+) kB$", proc.read_text(), re.MULTILINE) if proc.is_file() else None
decode = [(float(ms), int(n)) for ms, n in re.findall(r"(?<!prompt\s)(?<!\w)eval time\s*=\s*([\d.]+) ms /\s*(\d+) (?:runs|tokens)", log)]
seconds = sum(ms for ms, _ in decode) / 1000
tokens = sum(n for _, n in decode)
Path(sys.argv[3]).write_text(json.dumps({"schema_version": 1, "mode": "cpu", "gpu_layers": 0,
    "gpu_vram_peak_mib": None, "server_peak_rss_kib": int(memory[1]) if memory else None,
    "decode_reports": len(decode), "decode_seconds": seconds if decode else None,
    "decode_tokens": tokens if decode else None, "decode_tokens_per_second": tokens / seconds if seconds else None},
    sort_keys=True) + "\n", encoding="utf-8")
PY
[[ "$status" = 0 ]]
