"""CLI entry point for spark-ergo."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from spark_ergo.config import SINGLE_HOST_TRANSPORT
from spark_ergo.budget import compute_profile_budget
from spark_ergo.cluster import build_bringup_plan, probe_cluster_status
from spark_ergo.config import (
    DEFAULT_CLUSTER_CONFIG,
    REPO_ROOT,
    load_cluster_config,
    load_json,
    validate_cluster_config,
)
from spark_ergo.doctor import run_live_doctor, run_offline_doctor
from spark_ergo.ergoq_sharder import shard_ergoq_checkpoint
from spark_ergo.eval_gate import DEFAULT_QUALITY_SUITE, run_quality_gate
from spark_ergo.render import render_cluster_plan
from spark_ergo.shard import compute_rank_shard_plan

DEFAULT_NODES_LOCAL = REPO_ROOT / "config" / "nodes.json"
DEFAULT_NODES_EXAMPLE = REPO_ROOT / "config" / "nodes.example.json"


def _resolve_nodes_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    return DEFAULT_NODES_LOCAL if DEFAULT_NODES_LOCAL.exists() else DEFAULT_NODES_EXAMPLE


def cmd_validate(cfg_path: Path) -> int:
    cfg = load_cluster_config(cfg_path)
    errors = validate_cluster_config(cfg)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    all_ok = True
    for name in cfg["profiles"]:
        b = compute_profile_budget(cfg, name)
        expected_over = bool(cfg["profiles"][name].get("expected_over_budget"))
        status = "OK" if b.fits_container_limit else ("OVER, expected" if expected_over else "OVER")
        if not b.fits_container_limit and not expected_over:
            all_ok = False
        if b.gpu_capacity_gib_per_rank is not None:
            print(
                f"[{status}] {name:24s} VRAM={b.total_used_gib_per_rank:.2f}/"
                f"{b.gpu_capacity_gib_per_rank:.1f} GiB/card  "
                f"host RAM estimate/capacity={b.estimated_load_host_ram_gib:g}/"
                f"{b.host_ram_gib:g} GiB (container cap {b.host_container_limit_gib:g} GiB)"
            )
            continue
        print(
            f"[{status}] {name:24s} used={b.total_used_gib_per_rank:6.2f}/{b.container_limit_gib:.0f} GiB/rank "
            f"(free={b.free_headroom_gib_per_rank:5.2f} GiB)  kv={b.kv_pool_gib_per_rank:4.1f} GiB "
            f"({b.full_1m_contexts_held:.2f}x 1M)  roofline={b.raw_decode_roofline_tok_s:5.1f} tok/s (pre-DSpark)"
        )
    return 0 if all_ok else 1


def cmd_budget(cfg_path: Path, profile: str | None, as_json: bool) -> int:
    cfg = load_cluster_config(cfg_path)
    names = [profile] if profile else list(cfg["profiles"].keys())
    budgets = [compute_profile_budget(cfg, n) for n in names]

    if as_json:
        print(json.dumps([asdict(b) for b in budgets], indent=2))
        return 0

    header = (
        f"{'Profile':24s} {'Phase':18s} {'Wt/rk':>7s} {'Dft/rk':>6s} {'KV/rk':>6s} "
        f"{'Ovh/rk':>6s} {'Free':>6s} {'1M ctx':>7s} {'256K':>6s} {'Roofline':>10s}"
    )
    print(header)
    print("-" * len(header))
    for b in budgets:
        roofline = "n/a" if b.raw_decode_roofline_tok_s is None else f"{b.raw_decode_roofline_tok_s:6.1f} t/s"
        print(
            f"{b.profile:24s} {b.phase:18s} "
            f"{b.resident_weights_gib_per_rank:6.1f}G "
            f"{b.drafter_gib_per_rank:5.2f}G "
            f"{b.kv_pool_gib_per_rank:5.1f}G "
            f"{b.runtime_overhead_gib_per_rank:5.1f}G "
            f"{b.free_headroom_gib_per_rank:5.1f}G "
            f"{b.full_1m_contexts_held:6.2f}x "
            f"{b.full_256k_contexts_held:5.1f}x "
            f"{roofline}"
        )
        if b.gpu_capacity_gib_per_rank is not None:
            vram_label = "Modeled VRAM" if b.gpu_measurements is not None else "VRAM"
            print(
                f"  {vram_label} {b.total_used_gib_per_rank:.2f}/{b.gpu_capacity_gib_per_rank:.1f} GiB/card, "
                f"estimated host load RAM {b.estimated_load_host_ram_gib:g} GiB, "
                f"container RAM cap {b.host_container_limit_gib:g}/{b.host_ram_gib:g} GiB"
            )
            if b.startup_reference_mib_per_rank is not None:
                print(
                    f"  Startup estimate from a {b.startup_reference_mib_per_rank:g} MiB/card driver reference, "
                    f"RoPE {b.rope_cache_bytes_per_rank / 1024**2:.2f} MiB/card "
                    f"(saves {b.rope_cache_savings_bytes_per_rank / 1024**2:.2f} MiB)"
                )
            if b.gpu_measurements is not None:
                measurements = b.gpu_measurements
                startup = measurements["startup_mib_per_rank_at_2_seqs_512"]
                print(
                    f"  Measured startup at 2 sequences, chunk 512: "
                    f"{startup['capped']:,} MiB/card capped, {startup['uncapped']:,} uncapped"
                )
                for run in measurements["successful_sweep"]:
                    print(
                        f"  Measured load at {run['max_num_seqs']} sequences, chunk {run['chunk_tokens']}: "
                        f"{run['loaded_mib_per_rank']:,} MiB/card"
                    )
                failure = measurements["failed_startup"]
                print(
                    f"  Startup failed at {failure['max_num_seqs']} sequences, chunk {failure['chunk_tokens']}: "
                    f"needed {failure['required_kv_gib_per_rank']:.2f} GiB KV/card, "
                    f"available {failure['available_kv_gib_per_rank']:.2f} GiB"
                )
            if b.minimum_kv_gib_per_rank is not None:
                print(
                    f"  KV pool {b.kv_pool_gib_per_rank:.2f} GiB/card, "
                    f"planned minimum {b.minimum_kv_gib_per_rank:.2f} GiB/card "
                    f"({'fits' if b.fits_context else 'undersized'})"
                )
    return 0


def cmd_doctor(cfg_path: Path, nodes_path: Path | None, profile: str | None, live: bool, sharded_disk: bool) -> int:
    cfg = load_cluster_config(cfg_path)
    prof_name = profile or cfg["default_profile"]
    single_host = cfg["profiles"].get(prof_name, {}).get("transport") == SINGLE_HOST_TRANSPORT
    resolved_nodes = None if single_host else _resolve_nodes_path(nodes_path)
    nodes_cfg = {} if single_host else load_json(resolved_nodes)
    location = "local PCIe host" if single_host else f"nodes={resolved_nodes}"
    print(f"Doctor profile={prof_name} {location} mode={'live' if live else 'offline'}")
    results = (
        run_live_doctor(cfg, nodes_cfg, prof_name, sharded_disk=sharded_disk)
        if live
        else run_offline_doctor(cfg, nodes_cfg, prof_name)
    )
    ok = True
    for r in results:
        tag = "PASS" if r.ok else "FAIL"
        if not r.ok:
            ok = False
        print(f"  [{tag}] {r.name:28s} {r.detail}")
        if not r.ok and r.remediation:
            print(f"         fix: {r.remediation}")
    return 0 if ok else 1


def cmd_render(
    cfg_path: Path,
    nodes_path: Path | None,
    profile: str | None,
    image: str | None,
    as_json: bool,
    *,
    bind_host: str = "0.0.0.0",
    restart_policy: str = "unless-stopped",
    hf_cache_host_dir: str = "$HOME/.cache/huggingface",
    cache_host_dir: str = "$HOME/spark-ergo-cache",
    route_stats: bool = False,
    spec_tokens: int | None = None,
    max_num_seqs: int | None = None,
    decode_graph_sizes: str | None = None,
    compact_decode_workspace: bool = False,
    trim_startup_scratch: bool = False,
    startup_memory_report: bool = False,
    rope_cache_cap: bool | None = None,
    max_num_batched_tokens: int | None = None,
    moe_chunk_tokens: int | None = None,
    port: int | None = None,
    served_model_name: str | None = None,
    max_model_len: int | None = None,
    model_root: Path | None = None,
    shards_dir: Path | None = None,
    draft_dir: Path | None = None,
) -> int:
    cfg = load_cluster_config(cfg_path)
    prof_name = profile or cfg["default_profile"]
    prof = cfg["profiles"][prof_name]
    single_host = prof.get("transport") == SINGLE_HOST_TRANSPORT
    if any(value is not None for value in (port, served_model_name, max_model_len, model_root, shards_dir, draft_dir)):
        if not single_host or prof["engine"] != "vllm-tilelang-exl3":
            raise ValueError("Port, model name, context and model path overrides require a single-host EXL3 profile")
    if port is not None:
        if not 1 <= port <= 65535:
            raise ValueError("--port must be between 1 and 65535")
        prof["port"] = port
    if served_model_name is not None:
        if not served_model_name.strip():
            raise ValueError("--served-model-name must be nonempty")
        prof["served_model_name"] = served_model_name
    if max_model_len is not None:
        if not 1 <= max_model_len <= prof["max_model_len"]:
            raise ValueError(f"--max-model-len must be between 1 and {prof['max_model_len']}")
        prof["max_model_len"] = max_model_len
    if model_root is not None:
        for field in ("local_model_shards", "local_drafter"):
            prof[field] = str(model_root / Path(prof[field]).name)
    for field, path in (("local_model_shards", shards_dir), ("local_drafter", draft_dir)):
        if path is not None:
            if not path.is_absolute() or any(char in str(path) for char in ":\r\n"):
                raise ValueError("Model directory overrides must be absolute bind-mount paths")
            prof[field] = str(path)
    for field, value, flag in (
        ("max_num_batched_tokens", max_num_batched_tokens, "--max-num-batched-tokens"),
        ("tp_moe_chunk_tokens", moe_chunk_tokens, "--moe-chunk-tokens"),
    ):
        if value is not None:
            if prof.get("engine") != "vllm-tilelang-exl3" or value < 1:
                raise ValueError(f"{flag} needs a positive integer and an EXL3 vLLM profile")
            prof[field] = value
    if rope_cache_cap is not None:
        prof["rope_cache_cap"] = rope_cache_cap
    if max_num_seqs is not None:
        if max_num_seqs < 1:
            raise ValueError("--max-num-seqs must be a positive integer")
        prof["max_num_seqs"] = max_num_seqs
    if decode_graph_sizes is not None:
        if prof.get("engine") != "vllm-tilelang-exl3":
            raise ValueError("--decode-graph-sizes requires an EXL3 vLLM profile")
        try:
            prof["decode_cudagraph_capture_request_sizes"] = [
                int(part) for part in decode_graph_sizes.split(",")
            ]
        except ValueError as exc:
            raise ValueError("--decode-graph-sizes needs comma-separated request counts") from exc
    if compact_decode_workspace:
        prof["compact_decode_workspace"] = True
    if trim_startup_scratch:
        prof["trim_startup_scratch"] = True
    if startup_memory_report:
        prof["startup_memory_report"] = True
    if route_stats:
        prof["route_stats"] = True
    if spec_tokens is not None:
        if prof.get("engine") != "vllm-tilelang-exl3":
            raise ValueError("--spec-tokens requires an EXL3 vLLM profile")
        max_spec = cfg["dspark_architecture"]["block_size"]
        if not 0 <= spec_tokens <= max_spec:
            raise ValueError(f"--spec-tokens must be between 0 and {max_spec}")
        prof["speculative_decoding"] = spec_tokens > 0
        if spec_tokens > 0:
            prof["num_speculative_tokens"] = spec_tokens
    nodes_cfg = {} if single_host else load_json(_resolve_nodes_path(nodes_path))

    plan = render_cluster_plan(
        cfg, nodes_cfg, prof_name, image=image, bind_host=bind_host,
        restart_policy=restart_policy, hf_cache_host_dir=hf_cache_host_dir,
        cache_host_dir=cache_host_dir,
    )
    if as_json:
        print(json.dumps(plan, indent=2))
        return 0

    for item in plan:
        role = "HEAD" if item["head"] else "WORKER"
        if single_host:
            print(f"# {item['node']} (single-host TP4)")
        else:
            print(f"# Rank {item['rank']} ({item['node']} @ {item['management_ip']}, {role})")
        print(item["shell"])
        print()
    return 0


def cmd_eval(
    base_url: str,
    model: str,
    suite_path: Path,
    reference_path: Path | None,
    output_path: Path | None,
    no_determinism: bool,
    api_key: str,
) -> int:
    report = run_quality_gate(
        base_url=base_url,
        model=model,
        suite_path=suite_path,
        reference_path=reference_path,
        check_determinism=not no_determinism,
        api_key=api_key,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    status = "PASS" if s["gate_passed"] else "FAIL"
    print(
        f"[{status}] {report['suite_name']} model={model} "
        f"cases={s['cases_passed']}/{s['cases_total']} "
        f"tool={s['tool_pass_rate']:.0%} det_diffs={s['determinism_diffs']}"
    )
    if s["mean_kl"] is not None:
        print(
            f"       KL vs ref: mean_kl={s['mean_kl']:.4f} "
            f"top1={s['top1_agreement']:.2%} ({s['aligned_kl_tokens']} tokens)"
        )
    for r in report["results"]:
        tag = "OK" if r["passed"] else "FAIL"
        print(f"  [{tag}] {r['id']:24s} ({r['domain']:17s}) det={r['deterministic']} {r['detail']}")
    return 0 if s["gate_passed"] else 1


def cmd_shard_plan(cfg_path: Path, profile: str | None, as_json: bool) -> int:
    cfg = load_cluster_config(cfg_path)
    names = [profile] if profile else list(cfg["profiles"].keys())
    plans = [compute_rank_shard_plan(cfg, n) for n in names]
    if as_json:
        print(json.dumps([asdict(p) for p in plans], indent=2))
        return 0
    header = f"{'Profile':24s} {'Unsharded':>10s} {'Sharded/rk':>11s} {'Saved/rk':>9s} {'Exp/rk':>7s} {'Fits 460G?':>11s}"
    print(header)
    print("-" * len(header))
    for p in plans:
        print(
            f"{p.profile:24s} {p.unsharded_disk_gib:9.1f}G {p.sharded_disk_gib_per_rank:10.1f}G "
            f"{p.disk_savings_gib_per_rank:8.1f}G {p.local_experts_per_rank:3d}/{p.total_experts:<3d} "
            f"{'YES' if p.fits_460gib_free_nvme else 'NO':>11s}"
        )
    return 0


def cmd_cluster(
    cfg_path: Path,
    nodes_path: Path | None,
    profile: str | None,
    action: str,
    image: str | None,
    as_json: bool,
) -> int:
    cfg = load_cluster_config(cfg_path)
    resolved_nodes = _resolve_nodes_path(nodes_path)
    nodes_cfg = load_json(resolved_nodes)
    prof_name = profile or cfg["default_profile"]

    if action == "plan":
        plan = build_bringup_plan(cfg, nodes_cfg, prof_name, image=image)
        if as_json:
            print(json.dumps(plan, indent=2))
            return 0
        print(f"Bring-up plan for {prof_name} (head={plan['head_ip']}, sharded={plan['sharded_disk_gib_per_rank']} GiB/rank):")
        for st in plan["steps"]:
            print(f"  {st['step']}. {st['name']}")
            if "command" in st:
                print(f"     $ {st['command']}")
            if "note" in st:
                print(f"     note: {st['note']}")
        return 0

    statuses = probe_cluster_status(nodes_cfg, tp_size=int(cfg["profiles"][prof_name]["tp_size"]))
    if as_json:
        print(json.dumps([asdict(s) for s in statuses], indent=2))
    else:
        for s in statuses:
            if not s.reachable:
                print(f"  [DOWN] {s.node} (r{s.rank} @ {s.management_ip}): {s.error}")
            else:
                conflict = f" CONFLICT={s.protected_conflict}" if s.protected_conflict else ""
                print(
                    f"  [UP]   {s.node} (r{s.rank} @ {s.management_ip}): "
                    f"port8000={'busy' if s.port_8000_busy else 'free'} containers={s.containers}{conflict}"
                )
    has_conflict = any(s.protected_conflict or not s.reachable for s in statuses)
    return 1 if has_conflict else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="spark-ergo", description="4x DGX Spark recipe tools for Amazon Ergo")
    p.add_argument(
        "--cluster-config",
        type=Path,
        default=DEFAULT_CLUSTER_CONFIG,
        help="Path to cluster.json",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="Validate cluster.json schema and per-rank memory budgets")

    p_budget = sub.add_parser("budget", help="Print per-rank memory, KV, and bandwidth roofline table")
    p_budget.add_argument("--profile", default=None, help="Inspect a single profile")
    p_budget.add_argument("--json", action="store_true", help="Emit JSON")

    p_doc = sub.add_parser("doctor", help="Run read-only preflight checks (offline or --live SSH)")
    p_doc.add_argument("--profile", default=None, help="Profile to validate (default from cluster.json)")
    p_doc.add_argument("--nodes", type=Path, default=None, help="Node map JSON (default config/nodes.json or example)")
    p_doc.add_argument("--live", action="store_true", help="Run read-only SSH probes on all cluster nodes")
    p_doc.add_argument("--sharded-disk", action="store_true", help="Check free disk against per-rank EP4 sharded size")

    p_ren = sub.add_parser("render", help="Render deterministic per-rank docker run + serving commands")
    p_ren.add_argument("--profile", default=None, help="Profile to render (default from cluster.json)")
    p_ren.add_argument("--nodes", type=Path, default=None, help="Node map JSON")
    p_ren.add_argument("--image", default=None, help="Override container image tag")
    p_ren.add_argument("--bind-host", default="0.0.0.0", help="vLLM API bind address")
    p_ren.add_argument("--restart-policy", default="unless-stopped", help="Docker restart policy")
    p_ren.add_argument("--hf-cache-dir", default="$HOME/.cache/huggingface", help="Host Hugging Face cache directory")
    p_ren.add_argument("--cache-dir", default="$HOME/spark-ergo-cache", help="Host runtime cache directory")
    p_ren.add_argument("--route-stats", action="store_true", help="Enable expert counters and force eager EXL3 execution")
    p_ren.add_argument("--spec-tokens", type=int, help="Fixed EXL3 draft depth. Use 0 to disable speculation")
    p_ren.add_argument("--max-num-seqs", type=int, help="Override the profile's sequence cap")
    p_ren.add_argument("--decode-graph-sizes", help="Comma-separated EXL3 graph capture request counts")
    p_ren.add_argument("--compact-decode-workspace", action="store_true", help="Bound eager decode scratch by profile rows")
    p_ren.add_argument("--trim-startup-scratch", action="store_true", help="Clear cached MoE scratch before KV allocation")
    p_ren.add_argument("--startup-memory-report", action="store_true", help="Log per-rank allocator and named storage at startup")
    p_ren.add_argument("--rope-cache-cap", action=argparse.BooleanOptionalAction, default=None,
                       help="Cap Ergo and DSpark rotary storage to context plus lookahead")
    p_ren.add_argument("--max-num-batched-tokens", type=int, help="Override the EXL3 scheduler token budget")
    p_ren.add_argument("--moe-chunk-tokens", type=int, help="Override the EXL3 MoE chunk size")
    p_ren.add_argument("--port", type=int, help="Override the single-host vLLM API port")
    p_ren.add_argument("--served-model-name", help="Override the single-host model alias")
    p_ren.add_argument("--max-model-len", type=int, help="Lower the single-host context limit")
    p_ren.add_argument("--model-root", type=Path, help="Parent of the local TP4 and draft directories")
    p_ren.add_argument("--shards-dir", type=Path, help="Override the local TP4 shard directory")
    p_ren.add_argument("--draft-dir", type=Path, help="Override the local draft checkpoint directory")
    p_ren.add_argument("--json", action="store_true", help="Emit JSON")

    p_eval = sub.add_parser("eval", help="Run quality, tool-calling, determinism, and KL gate against an endpoint")
    p_eval.add_argument("--base-url", required=True, help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8000)")
    p_eval.add_argument("--model", required=True, help="Served model name")
    p_eval.add_argument("--suite", type=Path, default=DEFAULT_QUALITY_SUITE, help="Quality suite JSON path")
    p_eval.add_argument("--reference", type=Path, default=None, help="Reference eval JSON for token-level KL comparison")
    p_eval.add_argument("--output", type=Path, default=None, help="Write immutable JSON manifest to path")
    p_eval.add_argument("--no-determinism", action="store_true", help="Skip second temp=0 pass")
    p_eval.add_argument("--api-key", default="EMPTY", help="Bearer token")

    p_shard = sub.add_parser("shard-plan", help="Compute per-rank EP4/TP4 disk sharding savings")
    p_shard.add_argument("--profile", default=None, help="Inspect a single profile")
    p_shard.add_argument("--json", action="store_true", help="Emit JSON")

    p_ergoq = sub.add_parser("shard-ergoq", help="Stream-split an ergoq-1 EXL3 checkpoint into per-rank EP dirs")
    p_ergoq.add_argument("--src", type=Path, required=True, help="Source ergoq-1 snapshot directory")
    p_ergoq.add_argument("--out", type=Path, required=True, help="Output root directory (creates rank-0..rank-N)")
    p_ergoq.add_argument("--tp-size", type=int, default=4, help="Number of EP/TP ranks (default 4)")
    p_ergoq.add_argument("--num-experts", type=int, default=256, help="Total routed experts per layer (default 256)")

    p_cl = sub.add_parser("cluster", help="Safe read-only cluster status and ordered bring-up plan")
    p_cl.add_argument("action", choices=["status", "plan"], help="Cluster sub-action")
    p_cl.add_argument("--profile", default=None, help="Profile to inspect")
    p_cl.add_argument("--nodes", type=Path, default=None, help="Node map JSON")
    p_cl.add_argument("--image", default=None, help="Override image tag")
    p_cl.add_argument("--json", action="store_true", help="Emit JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        return cmd_validate(args.cluster_config)
    if args.command == "budget":
        return cmd_budget(args.cluster_config, args.profile, args.json)
    if args.command == "doctor":
        return cmd_doctor(args.cluster_config, args.nodes, args.profile, args.live, args.sharded_disk)
    if args.command == "render":
        try:
            return cmd_render(
                args.cluster_config, args.nodes, args.profile, args.image, args.json,
                bind_host=args.bind_host, restart_policy=args.restart_policy,
                hf_cache_host_dir=args.hf_cache_dir, cache_host_dir=args.cache_dir,
                route_stats=args.route_stats, spec_tokens=args.spec_tokens,
                max_num_seqs=args.max_num_seqs, decode_graph_sizes=args.decode_graph_sizes,
                compact_decode_workspace=args.compact_decode_workspace,
                trim_startup_scratch=args.trim_startup_scratch, startup_memory_report=args.startup_memory_report,
                rope_cache_cap=args.rope_cache_cap, max_num_batched_tokens=args.max_num_batched_tokens,
                moe_chunk_tokens=args.moe_chunk_tokens,
                port=args.port, served_model_name=args.served_model_name,
                max_model_len=args.max_model_len, model_root=args.model_root,
                shards_dir=args.shards_dir, draft_dir=args.draft_dir,
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.command == "eval":
        return cmd_eval(
            args.base_url,
            args.model,
            args.suite,
            args.reference,
            args.output,
            args.no_determinism,
            args.api_key,
        )
    if args.command == "shard-plan":
        return cmd_shard_plan(args.cluster_config, args.profile, args.json)
    if args.command == "shard-ergoq":
        stats = shard_ergoq_checkpoint(
            args.src,
            args.out,
            tp_size=args.tp_size,
            num_experts=args.num_experts,
        )
        print(
            f"Sharded {stats.source_files} files ({stats.total_input_bytes / (1024**3):.2f} GiB) -> "
            + ", ".join(
                f"rank-{r}={b / (1024**3):.2f} GiB ({e} experts)"
                for r, (b, e) in enumerate(zip(stats.per_rank_bytes, stats.experts_per_rank))
            )
        )
        return 0
    if args.command == "cluster":
        return cmd_cluster(args.cluster_config, args.nodes, args.profile, args.action, args.image, args.json)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
