import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pcie-500k-measured-argv.json"


class ReleaseLauncherTests(unittest.TestCase):
    def dry_run(self, cwd, *args, **overrides):
        return subprocess.check_output(
            ["bash", "./start.sh", *args],
            cwd=cwd,
            env={"PATH": os.environ["PATH"], "DRY_RUN": "1", **overrides},
            text=True,
        )

    def rendered_command(self, output):
        return shlex.split(next(line for line in output.splitlines() if line.startswith("docker run -d ")))

    def test_shell_syntax(self):
        for path in ("start.sh", "stop.sh", "scripts/config.sh"):
            subprocess.run(["bash", "-n", path], cwd=ROOT, check=True)

    def test_matches_measured_command_and_release_alias(self):
        measured = json.loads(FIXTURE.read_text())
        old_profile = "tp4-pcie-exl3-250-500k"
        old_image = "spark-ergo-sm120:dev"
        self.assertEqual(
            self.rendered_command(self.dry_run(
                ROOT, PROFILE=old_profile, IMAGE=old_image, SERVED_MODEL_NAME=f"amazon-ergo-{old_profile}",
            )),
            measured,
        )
        measured[measured.index("--served-model-name") + 1] = "amazon-ergo"
        self.assertEqual(
            self.rendered_command(self.dry_run(ROOT, PROFILE=old_profile, IMAGE=old_image)),
            measured,
        )

    def test_default_profile_enables_the_prefix_backport_at_rs16(self):
        command = self.rendered_command(self.dry_run(ROOT))
        self.assertIn("SPARK_ERGO_PROFILE=tp4-pcie-exl3-250-500k-v11", command)
        self.assertIn("spark-ergo-sm120:v1.1", command)
        self.assertIn("SPARK_ERGO_DECODE_RS_MIN_TOKENS=16", command)
        self.assertIn("SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS=1", command)
        self.assertEqual(command[command.index("--prefix-cache-retention-interval") + 1], "8192")
        compilation = json.loads(command[command.index("--compilation-config") + 1])
        self.assertEqual(compilation["decode_cudagraph_capture_request_sizes"], [1, 2, 4, 8])

    def test_dry_run_uses_dotenv_without_executing_it_or_writing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path(directory)
            for name in ("bin", "config", "scripts", "spark_ergo", "start.sh", "upstreams.lock.json"):
                (cwd / name).symlink_to(ROOT / name)
            model_root = cwd / "folder with spaces"
            (cwd / ".env").write_text(
                f'MODEL_ROOT="{model_root}"\nPORT=8002\nCHUNK_TOKENS=512\n'
                'MAX_NUM_SEQS=2\nMAX_MODEL_LEN=262144\nSKIP_GATE=1\n'
                'SERVED_MODEL_NAME=$(touch changed)\n'
            )
            before = set(cwd.iterdir())
            output = self.dry_run(cwd, PORT="8003")
            command = self.rendered_command(output)
            self.assertEqual(command[command.index("--port") + 1], "8003")
            self.assertEqual(command[command.index("--max-model-len") + 1], "262144")
            self.assertEqual(command[command.index("--max-num-batched-tokens") + 1], "512")
            self.assertIn("SPARK_ERGO_TP_MOE_CHUNK_TOKENS=512", command)
            self.assertIn(f"{model_root}/ergo-exl3-250-tp4:/model:ro", command)
            self.assertIn("$(touch changed)", command)
            self.assertNotIn("./bin/spark-ergo eval", output)
            self.assertEqual(set(cwd.iterdir()), before)

    def stage_checkpoint(self, path, *, tokenizer=False):
        path.mkdir(parents=True)
        (path / "config.json").write_text("{}")
        if tokenizer:
            (path / "tokenizer.model").write_bytes(b"fixture")

    def stage_shards(self, root, ranks=range(4)):
        for rank in ranks:
            shard = root / f"rank-{rank}"
            self.stage_checkpoint(shard, tokenizer=True)
            (shard / "spark_ergo_tp_shard.json").write_text(json.dumps({
                "mode": "tp_moe",
                "tp_rank": rank,
                "tp_size": 4,
                "moe_intermediate_size_local": 1024,
            }))

    def pinned_revision(self, source):
        return json.loads((ROOT / "upstreams.lock.json").read_text())["sources"][source]["revision"]

    def low_disk_path(self, root):
        df = root / "df"
        df.write_text("#!/bin/sh\nprintf 'fake 1024 1024 0 100%% /\\n'\n")
        df.chmod(0o755)
        return f"{root}:{os.environ['PATH']}"

    def test_complete_install_skips_disk_check_even_with_zero_free_space(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            path = self.low_disk_path(models)
            self.stage_checkpoint(models / "Ergo-1.1T-EXL3-4x-DGX-Sparks", tokenizer=True)
            self.stage_checkpoint(models / "Ergo-dspark-EXL3-4bit")
            self.stage_shards(models / "ergo-exl3-250-tp4")
            state = models / ".spark-ergo-release"
            state.mkdir()
            for source in ("ergo_exl3_mia_250", "ergo_dspark_exl3_4bit"):
                (state / source).write_text(self.pinned_revision(source) + "\n")

            output = self.dry_run(ROOT, MODEL_ROOT=str(models), PATH=path)
            self.assertNotIn("df -Pk", output)
            self.assertNotIn("hf download", output)
            self.assertNotIn("shard_ergo_tp4.py", output)

    def test_external_directories_reuse_packs_and_shard_only_missing_rank(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            path = self.low_disk_path(models)
            target, draft, shards = (models / name for name in ("raw target", "raw draft", "TP4 output"))
            self.stage_checkpoint(target, tokenizer=True)
            self.stage_checkpoint(draft)
            self.stage_shards(shards, range(3))
            draft_receipt = draft / ".spark-ergo-revision"
            draft_receipt.write_text(self.pinned_revision("ergo_dspark_exl3_4bit") + "\n")

            settings = dict(MODEL_ROOT=str(models / "state"), TARGET_DIR=str(target), DRAFT_DIR=str(draft),
                            SHARDS_DIR=str(shards), PATH=path)
            run = subprocess.run(
                ["bash", "./start.sh"], cwd=ROOT, capture_output=True, check=True, text=True,
                env={"DRY_RUN": "1", **settings},
            )
            self.assertIn(f"reusing {target} with an unverified revision", run.stderr)
            self.assertNotIn(f"reusing {draft}", run.stderr)
            command = self.rendered_command(run.stdout)
            self.assertIn(f"{shards}:/model:ro", command)
            self.assertIn(f"{draft}:/dspark:ro", command)
            self.assertNotIn("hf download", run.stdout)
            self.assertIn("need 135.00 GiB, 0.00 GiB free", run.stdout)
            sharder, = [shlex.split(line) for line in run.stdout.splitlines() if "shard_ergo_tp4.py" in line]
            self.assertIn(f"{target}:/target:ro", sharder)
            self.assertIn(f"{shards}:/shards:rw", sharder)
            self.assertIn("/shards/rank-3", sharder)
            self.assertFalse((models / "state").exists())

            stubs = {
                "docker": r'''case "$1" in info) printf '{"nvidia":{}}\n';; *) exit 99;; esac''',
                "nvidia-smi": "printf '12.0, 97251, 97251\\n%.0s' 0 1 2 3",
                "uname": "printf 'Linux x86_64\\n'",
            }
            for name, body in stubs.items():
                stub = models / name
                stub.write_text(f"#!/bin/sh\n{body}\n")
                stub.chmod(0o755)
            failed = subprocess.run(
                ["bash", "./start.sh"], cwd=ROOT, capture_output=True, text=True,
                env={"DRY_RUN": "0", "MIN_HOST_RAM_GIB": "1", **settings},
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("need 135.00 GiB, 0.00 GiB free", failed.stderr)
            self.assertNotIn("shard_ergo_tp4.py", failed.stdout)

            draft_receipt.write_text("wrong-revision\n")
            run = subprocess.run(
                ["bash", "./start.sh"], cwd=ROOT, capture_output=True, text=True, env={"DRY_RUN": "1", **settings},
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("does not match pinned revision", run.stderr)

    def test_complete_shard_tokenizers_need_no_source_tokenizer_or_hf(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            self.stage_checkpoint(models / "Ergo-1.1T-EXL3-4x-DGX-Sparks")
            draft = models / "ready draft"
            self.stage_checkpoint(draft)
            self.stage_shards(models / "ergo-exl3-250-tp4")
            output = self.dry_run(ROOT, MODEL_ROOT=str(models), DRAFT_DIR=str(draft))
            self.assertNotIn("hf download", output)
            self.assertNotIn("shard_ergo_tp4.py", output)
            self.assertNotIn("df -Pk", output)

    def test_running_container_must_belong_to_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            models = Path(directory)
            docker = models / "docker"
            docker.write_text(
                '#!/bin/sh\n'
                'case "$1" in\n'
                '  info) exit 0 ;;\n'
                '  container) printf "test-container true\\n" ;;\n'
                '  stop) printf "%s\\n" "$2" > "$MODEL_ROOT/stopped" ;;\n'
                '  *) exit 2 ;;\n'
                'esac\n'
            )
            docker.chmod(0o755)
            env = {"PATH": f"{models}:{os.environ['PATH']}", "MODEL_ROOT": str(models)}
            unmanaged = subprocess.run(
                ["bash", "./stop.sh"], cwd=ROOT, env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(unmanaged.returncode, 0)
            self.assertIn("already exists", unmanaged.stderr)
            self.assertFalse((models / "stopped").exists())

            state = models / ".spark-ergo-release"
            state.mkdir()
            (state / "container-id").write_text("test-container\n")
            subprocess.run(
                ["bash", "./stop.sh"], cwd=ROOT, env=env, capture_output=True, check=True,
            )
            self.assertEqual((models / "stopped").read_text(), "test-container\n")
