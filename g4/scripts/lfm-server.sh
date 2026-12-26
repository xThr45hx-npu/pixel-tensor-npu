#!/system/bin/sh
# lfm-server.sh start|stop|status [extra llama-server args] — LFM2.5-8B-A1B on the Tensor G4 (Pixel 9 Pro XL), OpenAI API on
# 127.0.0.1:8100, 128k context.
# Every matmul runs on the G4 NPU through ggml-g4npu (libnpu_g4, raw /dev/edgetpu, no vendor libraries):
#   attention too (decode + prompts): fp16 K/V copy in NPU memory, chunk programs per 1k/4k/16k positions;
#   dense + lm_head as int4 + Hadamard (KLD 0.271 vs a BF16-dense reference; stock Q4_0 = 0.285), MoE experts as one fused
#   NPU program each (Gnarl's rotated per-channel int4), 16-row programs so prompts run on the NPU too.
# The CPU runs only the small ops (norms, conv, attention, router) on one pinned thread (-t 1); -tb 4 for prompt CPU ops.
# REA=off (default: template no-think mode) | auto | on — set it here: a later -rea on the command line does NOT clear
# the template flag an earlier -rea off set. MODE=cpu: CPU-only baseline (stock Q4_0, 4 threads) for comparisons. Run as root: su 0 -c 'sh .../lfm-server.sh start'
D=/data/local/tmp/lfm; PID=$D/lfm-server.pid; LOG=$D/lfm-server.log
running() { [ -f $PID ] && kill -0 "$(cat $PID)" 2>/dev/null; }
case "$1" in
  start)
    shift
    running && { echo "already running (pid $(cat $PID))"; exit 0; }
    COMMON="--alias lfm2.5-8b-a1b --host 127.0.0.1 --port 8100 -c 128000 -np 1 -fa on --no-repack
      -b 512 -ub 512 --ctx-checkpoints 16 -n -1 --jinja --chat-template-file $D/LFM2.5-8B-A1B.chat_template.jinja
      -rea ${REA:-off} --temp 0.2 --top-k 80 --repeat-penalty 1.05"
    if [ "$MODE" = cpu ]; then
      cd $D/bin || exit 1
      setsid env -u LD_PRELOAD LD_LIBRARY_PATH=$D/bin ./llama-server -m $D/LFM2.5-8B-A1B-Q4_0.gguf $COMMON -ctk turbo3 -ctv turbo3 --cache-ram 512 -t 4 -tb 4 "$@" > $LOG 2>&1 < /dev/null &
    else
      cd $D/bin-bf16 || exit 1
      setsid env -u LD_PRELOAD LD_LIBRARY_PATH=$D/bin-bf16 G4NPU_KERNELS=$D/g4npu_kernels16 G4NPU_EXPERTS=rot \
        ./llama-server -m $D/LFM2.5-8B-A1B-g4npu-thinkswitch3.gguf $COMMON -ctk q8_0 -ctv q8_0 --cache-ram 512 -t 1 -tb 4 --poll 0 "$@" > $LOG 2>&1 < /dev/null &
      # q8_0: the NPU attention needs an unrotated cache (turbo KV rotates q/k/v in the graph); llama's copy only serves CPU
      # fallbacks. RAM prompt-cache / slot restores write KV cells outside the graph: llama_kv_cache::state_read_data calls
      # ggml_backend_g4npu_kv_restored, which re-copies those cells into the NPU's fp16 copy (688 cells x 6 layers: 2.4 ms).
      # Not covered yet: context shift (--context-shift, off by default) rewrites K in place.
    fi
    echo $! > $PID; echo "started ${MODE:-npu} (pid $!), log $LOG" ;;
  stop)
    running && kill "$(cat $PID)" && echo "stopped (pid $(cat $PID))" || echo "not running"; rm -f $PID
    # SIGTERM skips the backend's atexit clock restore: put the DRAM / NPU floors back to their minimums
    sleep 1; echo 421000 > /sys/class/devfreq/17000010.devfreq_mif/min_freq; echo 226000000 > /sys/class/devfreq/1a000000.rio/min_freq ;;
  status)
    if running; then p=$(cat $PID); echo "running (pid $p)"; grep -E "^(VmRSS|RssAnon|RssFile|RssShmem)" /proc/$p/status
    else echo "not running"; fi ;;
  *) echo "usage: [MODE=cpu] $0 start|stop|status [extra llama-server args]"; exit 1 ;;
esac
