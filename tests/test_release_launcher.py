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
