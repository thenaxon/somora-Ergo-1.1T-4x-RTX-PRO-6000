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
    --spec-tokens "$SPEC_TOKENS" --shards-dir "$shards_dir" --draft-dir "$draft_dir" --restart-policy no)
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
    local runtime installed
    print_command docker info --format '{{json .Runtimes}}'
    print_command awk '/^MemTotal:/ {print $2}' /proc/meminfo
    if [[ $DRY_RUN == 0 ]]; then
        [[ $(uname -sm) == 'Linux x86_64' ]] || fail 'This recipe requires x86-64 Linux'
        runtime=$(docker info --format '{{json .Runtimes}}')
        [[ $runtime == *'"nvidia"'* ]] || fail 'Configure NVIDIA Container Toolkit with Docker'
        installed=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
        # MemTotal excludes RAM reserved by Linux and firmware.
        (( installed >= (MIN_HOST_RAM_GIB - 2) * 1024 * 1024 )) ||
            fail "This recipe requires $MIN_HOST_RAM_GIB GiB of installed host RAM"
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

artifact_receipt() {
    local source=$1 destination=$2 external=$3
    if [[ -n $external ]]; then
        printf '%s/.spark-ergo-revision\n' "$destination"
    else
        printf '%s/%s\n' "$state" "$source"
    fi
}

artifact_ready() {
    local source=$1 destination=$2 external=$3 receipt revision
    [[ -s $destination/config.json ]] || return 1
    receipt=$(artifact_receipt "$source" "$destination" "$external")
    if [[ -r $receipt ]]; then
        read -r _ revision <<< "$(pin "$source")"
        if [[ $(<"$receipt") == "$revision" ]]; then
            return 0
        fi
        if [[ -n $external ]]; then
            fail "Revision receipt $receipt does not match pinned revision $revision"
        fi
    elif [[ -n $external ]]; then
        printf 'spark-ergo: reusing %s with an unverified revision (no readable %s)\n' "$destination" "$receipt" >&2
        return 0
    fi
    return 1
}

download() {
    local source=$1 destination=$2 external=$3 repo revision receipt
    read -r repo revision <<< "$(pin "$source")"
    receipt=$(artifact_receipt "$source" "$destination" "$external")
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
    python3 -c 'import sys
from pathlib import Path
from spark_ergo.tokenizer import tokenizer_model_issue
if issue := tokenizer_model_issue(Path(sys.argv[1])):
    sys.exit(issue)' "$1"
}

prepare_tokenizer() {
    local repo revision
    if check_tokenizer "$target_dir" 2>/dev/null; then
        return
    fi
    read -r repo revision <<< "$(pin ergo_exl3_308)"
    if [[ $DRY_RUN == 0 ]]; then
        command -v hf >/dev/null || fail "Install the Hugging Face hf CLI"
    fi
    run hf download "$repo" tokenizer.model --revision "$revision" --local-dir "$target_dir"
    if [[ $DRY_RUN == 0 ]]; then
        check_tokenizer "$target_dir"
    fi
}

existing_parent() {
    local path=$1
    while [[ ! -d $path ]]; do path=$(dirname -- "$path"); done
    printf '%s\n' "$path"
}

add_disk_requirement() {
    local path=$1 kib=$2 parent device
    parent=$(existing_parent "$path")
    device=$(stat -Lc %d -- "$parent") || fail "Could not identify filesystem for $path"
    needed_kib[$device]=$((${needed_kib[$device]:-0} + kib))
    disk_path[$device]=$parent
}

check_disk() {
    local device path available required detail
    local -A needed_kib=() disk_path=()
    # Split the fresh-install estimate into target (400), draft (2) and
    # four shard ranks (87 each). Reserve extra dense copies across mounts.
    local budget_kib=$((MODEL_DISK_GIB * 1024 * 1024))
    if (( need_target )); then add_disk_requirement "$target_dir" "$((budget_kib * 400 / 750))"; fi
    if (( need_draft )); then add_disk_requirement "$draft_dir" "$((budget_kib * 2 / 750))"; fi
    if (( ${#shard_ranks[@]} )); then
        local per_rank=$((budget_kib * 87 / 750))
        if (( ! shared_shard_mount )) || [[ $(stat -Lc %d -- "$(existing_parent "$target_dir")") != \
            "$(stat -Lc %d -- "$(existing_parent "$shards_dir")")" ]]; then
            per_rank=$((per_rank + 48 * 1024 * 1024))
        fi
        add_disk_requirement "$shards_dir" "$((per_rank * ${#shard_ranks[@]}))"
        if (( ! need_target )) && ! check_tokenizer "$target_dir" 2>/dev/null; then
            # SentencePiece alone is small. A full pack estimate already covers it.
            add_disk_requirement "$target_dir" 16384
        fi
    fi
    for device in "${!needed_kib[@]}"; do
        path=${disk_path[$device]}
        required=${needed_kib[$device]}
        print_command df -Pk -- "$path"
        available=$(df -Pk -- "$path" | awk 'END {print $4}') || fail "Could not read free space for $path"
        [[ $available =~ ^[0-9]+$ ]] || fail "Could not read free space for $path"
        detail=$(awk -v path="$path" -v need="$required" -v free="$available"             'BEGIN {printf "Model artifacts on %s need %.2f GiB, %.2f GiB free", path, need / 1048576, free / 1048576}')
        if (( available < required && DRY_RUN == 0 )); then fail "$detail"; fi
        printf '# %s\n' "$detail"
    done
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

plan_artifacts() {
    local rank shard
    shard_ranks=()
    need_target=0
    need_draft=0
    shared_shard_mount=0
    if [[ $target_dir == "$model_dir/$target_rel" && $shards_dir == "$model_dir/$shards_rel" ]]; then
        shared_shard_mount=1
    fi
    for rank in 0 1 2 3; do
        shard=$shards_dir/rank-$rank
        if [[ -e $shard/spark_ergo_tp_shard.json ]]; then
            check_shard_marker "$shard" "$rank" || fail "Invalid shard marker in $shard"
            if [[ -s $shard/config.json ]] && check_tokenizer "$shard" 2>/dev/null; then
                continue
            fi
        fi
        shard_ranks+=("$rank")
    done
    if (( ${#shard_ranks[@]} )) && ! artifact_ready ergo_exl3_mia_250 "$target_dir" "$TARGET_DIR"; then
        need_target=1
    fi
    if ! artifact_ready ergo_dspark_exl3_4bit "$draft_dir" "$DRAFT_DIR"; then
        need_draft=1
    fi
}

prepare_shards() {
    local rank source destination
    local -a mounts
    (( ${#shard_ranks[@]} )) || return 0
    run mkdir -p -- "$shards_dir"
    if (( shared_shard_mount )); then
        mounts=(-v "$model_dir:/models:rw")
        source=/models/$target_rel
        destination=/models/$shards_rel
    else
        mounts=(-v "$target_dir:/target:ro" -v "$shards_dir:/shards:rw")
        source=/target
        destination=/shards
    fi
    for rank in "${shard_ranks[@]}"; do
        run docker run --rm --entrypoint python3 --user "$(id -u):$(id -g)" \
            "${mounts[@]}" "$IMAGE" scripts/shard_ergo_tp4.py \
            --src "$source" --dst "$destination/rank-$rank" --rank "$rank" --tp-size 4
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
    plan_artifacts
    check_disk
    if (( need_target )); then download ergo_exl3_mia_250 "$target_dir" "$TARGET_DIR"; fi
    if (( need_draft )); then download ergo_dspark_exl3_4bit "$draft_dir" "$DRAFT_DIR"; fi
    if (( ${#shard_ranks[@]} )); then prepare_tokenizer; fi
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
