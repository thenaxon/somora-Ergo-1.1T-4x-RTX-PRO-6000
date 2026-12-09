#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
fail() { printf 'spark-ergo: %s\n' "$*" >&2; exit 1; }
source scripts/config.sh

print_command() {
    printf '%q ' "$@"
    printf '\n'
}
run() {
    print_command "$@"
    if [[ $DRY_RUN == 0 ]]; then
        "$@"
    fi
}

inspect_format='{{.Id}} {{.State.Running}}'
inspect_container() {
    local row
    if row=$(docker container inspect --format "$inspect_format" "$container" 2>/dev/null); then
        read -r container_id running <<< "$row"
    else
        container_id=
        running=false
    fi
}
require_owned() {
    [[ -z $container_id ]] && return 0
    [[ -r $state/container-id && $(<"$state/container-id") == "$container_id" ]] ||
        fail "Container $container already exists and is not owned by this launcher's MODEL_ROOT"
}

action=${1:-start}
[[ $# -le 1 ]] || fail 'Usage: ./start.sh [start|restart|status|stop]'
case "$action" in
    start|restart|status|stop) ;;
    *) fail 'Usage: ./start.sh [start|restart|status|stop]' ;;
esac

if [[ $DRY_RUN == 0 ]]; then
    command -v docker >/dev/null || fail 'Install Docker Engine'
    docker info >/dev/null || fail 'Docker daemon is unavailable or access was denied'
    if [[ $action == start || $action == restart ]]; then
        mkdir -p -- "$state"
    fi
    if [[ -d $state ]]; then
        exec 9< "$state"
        flock -n 9 || fail 'Another launcher command is using this MODEL_ROOT'
    fi
    inspect_container
else
    print_command docker info
    print_command docker container inspect --format "$inspect_format" "$container"
fi

case "$action" in
    status)
        if [[ $DRY_RUN == 0 && -z $container_id ]]; then
            printf '%s is absent\n' "$container"
        else
            run docker ps -a --filter "name=^/${container}$"
        fi
        exit
        ;;
    stop)
        if [[ $DRY_RUN == 0 ]]; then
            require_owned
            [[ $running == true ]] || exit 0
        fi
        run docker stop "${container_id:-$container}"
        exit
        ;;
esac
if [[ $DRY_RUN == 0 ]]; then
    require_owned
fi

render=(./bin/spark-ergo render --profile "$profile" --image "$IMAGE"
    --bind-host "$BIND_HOST" --port "$PORT" --served-model-name "$SERVED_MODEL_NAME"
    --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$CHUNK_TOKENS" --moe-chunk-tokens "$MOE_CHUNK_TOKENS"
    --spec-tokens "$SPEC_TOKENS" --model-root "$MODEL_ROOT" --restart-policy no)
[[ -z $HF_CACHE_DIR ]] || render+=(--hf-cache-dir "$HF_CACHE_DIR")
[[ -z $RUNTIME_CACHE_DIR ]] || render+=(--cache-dir "$RUNTIME_CACHE_DIR")
print_command "${render[@]}"
plan=$("${render[@]}")
launch=$(sed -n '/^docker run /p' <<< "$plan")
[[ -n $launch ]] || fail 'The renderer did not return a Docker command'

gpu_query=(nvidia-smi --query-gpu=compute_cap,memory.total,memory.free --format=csv,noheader,nounits)
check_gpus() {
    local rows capability total free count=0
    print_command "${gpu_query[@]}"
    [[ $DRY_RUN == 0 ]] || return 0
    rows=$("${gpu_query[@]}") || fail 'nvidia-smi could not query local GPUs'
    while IFS=, read -r capability total free; do
        capability=${capability//[[:space:]]/}
        total=${total//[[:space:]]/}
        free=${free//[[:space:]]/}
        count=$((count + 1))
        [[ $capability == 12.0 && $total =~ ^[0-9]+$ && $free =~ ^[0-9]+$ ]] ||
            fail 'All four visible GPUs must be Blackwell compute capability 12.0'
        (( total >= MIN_GPU_GIB * 1024 )) || fail "GPU $count has only $total MiB total"
        if [[ ${1:-} == free ]]; then
            (( free >= MIN_FREE_GPU_GIB * 1024 && free >= 95420 )) ||
                fail "GPU $count has only $free MiB free. Free GPU memory before launching."
        fi
    done <<< "$rows"
    (( count == 4 )) || fail "This TP4 launch requires exactly four visible GPUs (found $count)"
}

check_host() {
    local runtime installed available existing
    print_command docker info --format '{{json .Runtimes}}'
    print_command awk '/^MemTotal:/ {print $2}' /proc/meminfo
    print_command df -Pk "$MODEL_ROOT"
    if [[ $DRY_RUN == 0 ]]; then
        [[ $(uname -sm) == 'Linux x86_64' ]] || fail 'This recipe requires x86-64 Linux'
        runtime=$(docker info --format '{{json .Runtimes}}')
        [[ $runtime == *'"nvidia"'* ]] || fail 'Configure NVIDIA Container Toolkit with Docker'
        installed=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
        # MemTotal excludes RAM reserved by Linux and firmware.
        (( installed >= (MIN_HOST_RAM_GIB - 2) * 1024 * 1024 )) ||
            fail "This recipe requires $MIN_HOST_RAM_GIB GiB of installed host RAM"
        available=$(df -Pk -- "$MODEL_ROOT" | awk 'END {print $4}')
        existing=$(du -sk -- "$MODEL_ROOT/$target_rel" "$MODEL_ROOT/$draft_rel" "$MODEL_ROOT/$shards_rel" 2>/dev/null |
            awk '{sum += $1} END {print sum+0}') || [[ -n $existing ]]
        (( available + existing >= MODEL_DISK_GIB * 1024 * 1024 )) ||
            fail "Allow $MODEL_DISK_GIB GiB for weights and TP4 shards on the MODEL_ROOT filesystem"
    fi
    if [[ ${running:-false} == true ]]; then
        check_gpus
    else
        check_gpus free
    fi
}

pin() {
    python3 -c 'import json, sys
entry = json.load(open("upstreams.lock.json"))["sources"][sys.argv[1]]
print(entry["repository"], entry["revision"])' "$1"
}

download() {
    local pin_data repo revision
    pin_data=$(pin "$1")
    read -r repo revision <<< "$pin_data"
    local destination=$2 receipt=$state/$1
    if [[ $DRY_RUN == 0 && -s $destination/config.json && -r $receipt && $(<"$receipt") == "$revision" ]]; then
        return
    fi
    if [[ $DRY_RUN == 0 ]]; then
        command -v hf >/dev/null || fail "Install the Hugging Face hf CLI"
    fi
    run hf download "$repo" --revision "$revision" --local-dir "$destination"
    if [[ $DRY_RUN == 0 ]]; then
        [[ -s $destination/config.json ]] || fail "Download incomplete in $destination"
        printf '%s\n' "$revision" > "$receipt"
    fi
}

check_tokenizer() {
    local command=(python3 -c 'import sys
from pathlib import Path
from spark_ergo.tokenizer import tokenizer_model_issue
if issue := tokenizer_model_issue(Path(sys.argv[1])):
    sys.exit(issue)' "$1")
    if [[ $DRY_RUN == 1 ]]; then
        print_command "${command[@]}"
    else
        "${command[@]}"
    fi
}

prepare_tokenizer() {
    local pin_data repo revision source=$MODEL_ROOT/$target_rel
    if [[ $DRY_RUN == 1 ]] || ! check_tokenizer "$source" 2>/dev/null; then
        pin_data=$(pin ergo_exl3_308)
        read -r repo revision <<< "$pin_data"
        if [[ $DRY_RUN == 0 ]]; then
            command -v hf >/dev/null || fail "Install the Hugging Face hf CLI"
        fi
        run hf download "$repo" tokenizer.model --revision "$revision" --local-dir "$source"
    fi
    check_tokenizer "$source"
}

build_image() {
    local limits=() builder quota
    local build_args=(--file docker/Dockerfile --tag "$IMAGE"
        --build-arg "BASE_IMAGE=$BASE_IMAGE" --build-arg "CUDA_ARCH=$CUDA_ARCH"
        --build-arg "TORCH_ARCH=$TORCH_ARCH" --build-arg "WITH_SPARKNET=$WITH_SPARKNET")
    if [[ $DRY_RUN == 0 ]] && docker image inspect "$IMAGE" >/dev/null 2>&1; then
        return
    fi
    if [[ -z $BUILD_MEM && -z $BUILD_CPUS ]]; then
        run docker build "${build_args[@]}" .
        return
    fi
    [[ -z $BUILD_MEM ]] || limits+=(--driver-opt "memory=$BUILD_MEM")
    if [[ -n $BUILD_CPUS ]]; then
        quota=$(python3 -c 'import sys; print(int(float(sys.argv[1])*100000))' "$BUILD_CPUS")
        (( quota >= 1000 )) || fail 'BUILD_CPUS must be at least 0.01'
        limits+=(--driver-opt "cpu-period=100000,cpu-quota=$quota")
    fi
    builder="spark-ergo-build-$$"
    run docker buildx create --name "$builder" --driver docker-container "${limits[@]}"
    if [[ $DRY_RUN == 0 ]]; then
        trap 'docker buildx rm "$builder" >/dev/null' EXIT
    fi
    run docker buildx build --builder "$builder" --load "${build_args[@]}" .
    run docker buildx rm "$builder"
    trap - EXIT
}

check_shard_marker() {
    python3 -c 'import json, sys
from pathlib import Path
marker = Path(sys.argv[1]) / "spark_ergo_tp_shard.json"
expected = {
    "mode": "tp_moe",
    "tp_size": 4,
    "tp_rank": int(sys.argv[2]),
    "moe_intermediate_size_local": 1024,
}
if json.loads(marker.read_text()) != expected:
    sys.exit(f"Unexpected TP4 shard metadata in {marker}")' "$1" "$2"
}

prepare_shards() {
    local rank shard
    for rank in 0 1 2 3; do
        shard=$MODEL_ROOT/$shards_rel/rank-$rank
        if [[ $DRY_RUN == 0 && -e $shard/spark_ergo_tp_shard.json ]]; then
            check_shard_marker "$shard" "$rank"
            if check_tokenizer "$shard" 2>/dev/null; then
                continue
            fi
        fi
        run docker run --rm --entrypoint python3 --user "$(id -u):$(id -g)" \
            -v "$MODEL_ROOT:/models:rw" "$IMAGE" scripts/shard_ergo_tp4.py \
            --src "/models/$target_rel" --dst "/models/$shards_rel/rank-$rank" \
            --rank "$rank" --tp-size 4
    done
}

ready_curl=(curl --fail --silent --show-error --noproxy '*' --max-time 2)
model_check=(python3 -c 'import json, sys
models = json.load(sys.stdin)["data"]
sys.exit(not any(model["id"] == sys.argv[1] for model in models))' "$SERVED_MODEL_NAME")
gate=(./bin/spark-ergo eval --base-url "$base_url" --model "$SERVED_MODEL_NAME")
if [[ $DRY_RUN == 0 ]]; then
    command -v curl >/dev/null || fail 'Install curl'
fi
if [[ ${running:-false} != true || $action == restart ]]; then
    check_host
    download ergo_exl3_mia_250 "$MODEL_ROOT/$target_rel"
    download ergo_dspark_exl3_4bit "$MODEL_ROOT/$draft_rel"
    prepare_tokenizer
    # The CPU sharder runs inside the recipe image, so build it first.
    build_image
    run docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE" -L
    prepare_shards

    if [[ $action == restart && ( $DRY_RUN == 1 || $running == true ) ]]; then
        run docker stop "${container_id:-$container}"
        check_gpus free
    fi
    if [[ -n ${container_id:-} || ( $DRY_RUN == 1 && $action == restart ) ]]; then
        run docker rm "${container_id:-$container}"
    fi
    printf '%s\n' "$launch"
    if [[ $DRY_RUN == 0 ]]; then
        check_gpus free
        container_id=$(bash -c "exec $launch")
        printf '%s\n' "$container_id" > "$state/container-id"
    fi
fi

if [[ $DRY_RUN == 1 ]]; then
    printf '# Poll until ready for up to %s seconds\n' "$READY_TIMEOUT"
    run "${ready_curl[@]}" "$base_url/health"
    printf '%s | %s\n' "$(print_command "${ready_curl[@]}" "$base_url/v1/models")" \
        "$(print_command "${model_check[@]}")"
else
    deadline=$((SECONDS + READY_TIMEOUT))
    while true; do
        running=$(docker container inspect --format '{{.State.Running}}' "$container_id" 2>/dev/null) ||
            fail "Server container disappeared. See docker ps -a"
        [[ $running == true ]] || fail "Server exited. See docker logs $container"
        if "${ready_curl[@]}" "$base_url/health" >/dev/null 2>&1 &&
            "${ready_curl[@]}" "$base_url/v1/models" 2>/dev/null | "${model_check[@]}" 2>/dev/null; then
            break
        fi
        (( SECONDS < deadline )) || fail "Readiness timed out waiting for $SERVED_MODEL_NAME at $base_url. See docker logs $container"
        sleep 2
    done
fi
if [[ $SKIP_GATE == 0 ]]; then
    gate_id="${container_id:-} $base_url $SERVED_MODEL_NAME"
    if [[ $DRY_RUN == 1 || ! -r $state/gate-id || $(<"$state/gate-id") != "$gate_id" ]]; then
        run "${gate[@]}"
        if [[ $DRY_RUN == 0 ]]; then
            printf '%s\n' "$gate_id" > "$state/gate-id"
        fi
    fi
fi
printf 'API endpoint: %s/v1 (model %s)\n' "$base_url" "$SERVED_MODEL_NAME"
