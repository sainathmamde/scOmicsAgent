# Serve Qwen3.8-27B with vLLM on a TSCC GPU node, then point scOmicsAgent at it.
# Paste this whole block into a login-node terminal. It defines functions and runs nothing
# until you call them:
#
#   serve_qwen            # submit the GPU job (edit the SLURM settings below first)
#   qwen_url              # wait for the server and print the URL to use
#   ping_qwen             # check tool calling works through scOmicsAgent
#   stop_qwen             # cancel the job
#
# Needs one ~80 GB GPU (A100/H100) for bf16 weights (~54 GB) plus KV cache.
# vLLM >= 0.17 is required for Qwen3.8.

QWEN_MODEL="${QWEN_MODEL:-Qwen/Qwen3.8-27B}"
QWEN_PORT="${QWEN_PORT:-8000}"
QWEN_ENV="${QWEN_ENV:-$HOME/envs/vllm}"          # python venv that has vllm installed
QWEN_PARTITION="${QWEN_PARTITION:-gpu}"          # <- your TSCC GPU partition
QWEN_ACCOUNT="${QWEN_ACCOUNT:-}"                 # <- your allocation, if required
QWEN_QOS="${QWEN_QOS:-}"
QWEN_HOURS="${QWEN_HOURS:-4}"
QWEN_LOG="$HOME/qwen_vllm_%j.log"

install_vllm() {
  if [ -x "$QWEN_ENV/bin/vllm" ]; then echo "vllm already in $QWEN_ENV"; return 0; fi
  python3 -m venv "$QWEN_ENV" || return 1
  "$QWEN_ENV/bin/pip" install -q --upgrade pip || return 1
  "$QWEN_ENV/bin/pip" install -q "vllm>=0.17" || return 1
  "$QWEN_ENV/bin/vllm" --version
}

serve_qwen() {
  if [ ! -x "$QWEN_ENV/bin/vllm" ]; then echo "Run install_vllm first"; return 1; fi
  local extra=""
  [ -n "$QWEN_ACCOUNT" ] && extra="$extra --account=$QWEN_ACCOUNT"
  [ -n "$QWEN_QOS" ] && extra="$extra --qos=$QWEN_QOS"
  local jid
  jid=$(sbatch --parsable --job-name=qwen-vllm --partition="$QWEN_PARTITION" $extra \
    --gres=gpu:1 --cpus-per-task=8 --mem=96G --time="${QWEN_HOURS}:00:00" \
    --output="$QWEN_LOG" \
    --wrap="$QWEN_ENV/bin/vllm serve $QWEN_MODEL --host 0.0.0.0 --port $QWEN_PORT \
      --max-model-len 65536 --gpu-memory-utilization 0.90 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3") || return 1
  echo "$jid" > "$HOME/.qwen_jobid"
  echo "Submitted job $jid. Log: ${QWEN_LOG/\%j/$jid}"
  echo "First start downloads ~54 GB of weights; run qwen_url to wait for it."
}

qwen_url() {
  local jid node log i
  jid=$(cat "$HOME/.qwen_jobid" 2>/dev/null) || { echo "No job; run serve_qwen"; return 1; }
  log="${QWEN_LOG/\%j/$jid}"
  for i in $(seq 1 120); do
    node=$(squeue -j "$jid" -h -o "%N" 2>/dev/null)
    if [ -n "$node" ] && grep -q "Application startup complete" "$log" 2>/dev/null; then
      export SCOMICSAGENT_BASE_URL="http://$node:$QWEN_PORT/v1"
      export SCOMICSAGENT_MODEL="vllm:$QWEN_MODEL"
      echo "Ready: $SCOMICSAGENT_BASE_URL  (SCOMICSAGENT_BASE_URL and SCOMICSAGENT_MODEL exported in this shell)"
      return 0
    fi
    if [ -z "$(squeue -j "$jid" -h 2>/dev/null)" ]; then
      echo "Job $jid is not running. Last log lines:"; tail -20 "$log" 2>/dev/null; return 1
    fi
    sleep 30
  done
  echo "Still starting after 60 min; check $log"
}

ping_qwen() {
  [ -z "$SCOMICSAGENT_BASE_URL" ] && { qwen_url || return 1; }
  python -m scomicsagent ping --model "vllm:$QWEN_MODEL" --base-url "$SCOMICSAGENT_BASE_URL"
}

stop_qwen() {
  local jid
  jid=$(cat "$HOME/.qwen_jobid" 2>/dev/null) && scancel "$jid" && rm -f "$HOME/.qwen_jobid" && echo "Cancelled $jid"
}

echo "Loaded: install_vllm, serve_qwen, qwen_url, ping_qwen, stop_qwen"
