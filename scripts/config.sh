#!/usr/bin/env bash
# Sourced by the PCIe launchers. Exported values take precedence over .env.
declare -A recipe_defaults=(
    [MODEL_ROOT]=/models
    [TARGET_DIR]=''
    [DRAFT_DIR]=''
    [SHARDS_DIR]=''
    [IMAGE]=spark-ergo-sm120:v1.1
    [PROFILE]=tp4-pcie-exl3-250-500k-v11
    [BASE_IMAGE]=docker.io/vllm/vllm-openai:amazon-fmr-ergo
    [CUDA_ARCH]=sm_120a
    [TORCH_ARCH]=12.0a
    [WITH_SPARKNET]=0
    [BUILD_MEM]=''
    [BUILD_CPUS]=''
    [BIND_HOST]=127.0.0.1
    [PORT]=8000
    [SERVED_MODEL_NAME]=amazon-ergo
    [MAX_MODEL_LEN]=500000
    [MAX_NUM_SEQS]=8
    [CHUNK_TOKENS]=1024
    [MOE_CHUNK_TOKENS]=''
    [SPEC_TOKENS]=7
    [HF_CACHE_DIR]=''
    [RUNTIME_CACHE_DIR]=''
    [MIN_GPU_GIB]=94
    [MIN_FREE_GPU_GIB]=94
    [MIN_HOST_RAM_GIB]=192
    [MODEL_DISK_GIB]=750
    [READY_TIMEOUT]=900
    [SKIP_GATE]=0
    [DRY_RUN]=0
)

if [[ -f .env ]]; then
    while IFS= read -r line || [[ -n $line ]]; do
        line=${line%$'\r'}
        [[ $line =~ ^[[:space:]]*(#|$) ]] && continue
        [[ $line =~ ^([A-Z_][A-Z_0-9]*)=(.*)$ ]] || fail 'Expected KEY=value in .env'
        key=${BASH_REMATCH[1]} value=${BASH_REMATCH[2]}
        [[ -v recipe_defaults[$key] ]] || fail "Unknown .env setting: $key"
        if [[ ! -v $key ]]; then
            if [[ $value == \"*\" || $value == \'*\' ]]; then
                value=${value:1:-1}
            fi
            printf -v "$key" '%s' "$value"
        fi
    done < .env
fi
for key in "${!recipe_defaults[@]}"; do
    if [[ ! -v $key ]]; then
        printf -v "$key" '%s' "${recipe_defaults[$key]}"
    fi
done
: "${MOE_CHUNK_TOKENS:=$CHUNK_TOKENS}"

case "$PROFILE" in
    tp4-pcie-exl3-250-500k|tp4-pcie-exl3-250-500k-v11) profile=$PROFILE ;;
    *) fail "Unknown release PROFILE: $PROFILE" ;;
esac
container=spark-ergo-pcie
state=$MODEL_ROOT/.spark-ergo-release
target_rel=Ergo-1.1T-EXL3-4x-DGX-Sparks
draft_rel=Ergo-dspark-EXL3-4bit
shards_rel=ergo-exl3-250-tp4

[[ $MODEL_ROOT == /* && $MODEL_ROOT != *:* && $MODEL_ROOT != *$'\n'* && $MODEL_ROOT != *$'\r'* ]] || fail 'MODEL_ROOT must be an absolute path without a colon'
for key in TARGET_DIR DRAFT_DIR SHARDS_DIR HF_CACHE_DIR RUNTIME_CACHE_DIR; do
    value=${!key}
    [[ -z $value || ( $value == /* && $value != *:* && $value != *$'\n'* && $value != *$'\r'* ) ]] || fail "$key must be an absolute path without a colon"
done
model_dir=$(realpath -m -- "$MODEL_ROOT")
target_dir=$(realpath -m -- "${TARGET_DIR:-$model_dir/$target_rel}")
draft_dir=$(realpath -m -- "${DRAFT_DIR:-$model_dir/$draft_rel}")
shards_dir=$(realpath -m -- "${SHARDS_DIR:-$model_dir/$shards_rel}")
for value in "$target_dir" "$draft_dir" "$shards_dir" "$model_dir"; do
    [[ $value != *:* && $value != *$'\n'* && $value != *$'\r'* ]] || fail "Invalid resolved model path: $value"
done
for key in MIN_GPU_GIB MIN_FREE_GPU_GIB MIN_HOST_RAM_GIB MODEL_DISK_GIB READY_TIMEOUT; do
    [[ ${!key} =~ ^[1-9][0-9]{0,5}$ ]] || fail "$key must be a positive integer"
done
[[ $DRY_RUN == [01] && $SKIP_GATE == [01] ]] || fail 'DRY_RUN and SKIP_GATE must be 0 or 1'
case "$BIND_HOST" in
    0.0.0.0) probe_host=127.0.0.1 ;;
    ::) probe_host='[::1]' ;;
    *:*) probe_host="[$BIND_HOST]" ;;
    *) probe_host=$BIND_HOST ;;
esac
base_url="http://$probe_host:$PORT"
