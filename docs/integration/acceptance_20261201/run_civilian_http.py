"""Replay the frozen civilian benchmark through the loopback test gateway.

Run with Python 3.10+ from a Git checkout. An optional --out-dir must be
a new directory outside the checkout. The default creates a temporary
directory outside the checkout. Results include stage command previews,
the gateway trace, offline score, request audit and transport_acceptance.json.
"""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RESULT_MODES = {
    "seed": "rethink",
    "initial": "norethink",
    "without_history": "rethink",
    "with_history": "rethink",
    "guarded": "rethink",
}


def child_environment():
    # Pass neither ambient gateway configuration nor proxy settings to children.
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "LANG", "LC_ALL", "TZ")
        if key in os.environ
    }
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", NO_PROXY="127.0.0.1")
    return env


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def verify_frozen_inputs(pack, manifest):
    for name, digest in manifest["sha256"].items():
        require(
            hashlib.sha256((pack / name).read_bytes()).hexdigest() == digest,
            f"Frozen input digest does not match: {name}",
        )


def run_stage(repo, pack, output, stage, env):
    trial = output / "trial"
    preview = subprocess.run(
        [sys.executable, "-B", pack / "run_stage.py", stage, trial, "--dry-run"],
        cwd=repo, env=env, check=True, capture_output=True, encoding="utf-8", timeout=15,
    )
    (output / f"preview_{stage}.txt").write_text(preview.stdout, encoding="utf-8")
    lines = preview.stdout.splitlines()
    stage_env = env.copy()
    if stage == "score":
        require(len(lines) == 1, "Unexpected offline score command preview")
        log = output / "score.log"
    else:
        require(len(lines) == 2, f"Unexpected {stage} command preview")
        setting = shlex.split(lines[0])
        require(
            len(setting) == 1 and setting[0].startswith("DATA_ROOT="),
            f"Missing input directory in the {stage} command preview",
        )
        stage_env["DATA_ROOT"] = setting[0].partition("=")[2]
        log = trial / "invocation_logs" / stage / "invocation-local-http.log"
        log.parent.mkdir(parents=True)
    command = shlex.split(lines[-1])
    if stage != "score":
        command.append("--simulated-gateway")
    with log.open("x", encoding="utf-8") as stream:
        stream.write(f"$ {shlex.join(command)}\n")
        stream.flush()
        result = subprocess.run(
            command, cwd=repo / "dev", env=stage_env,
            stdout=stream, stderr=subprocess.STDOUT, timeout=60,
        )
        stream.write(f"\nexit={result.returncode}\n")
    require(result.returncode == 0, f"{stage} exited {result.returncode}. See {log}")
    print(f"{stage}: exit 0", flush=True)


def wait_for_port(gateway, log):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        first, newline, _ = log.read_text(encoding="utf-8").partition("\n")
        if newline:
            key, _, port = first.partition("=")
            if key == "TEST_GATEWAY_PORT" and port.isdecimal() and 0 < int(port) < 65536:
                return int(port)
            break
        if gateway.poll() is not None:
            break
        time.sleep(0.05)
    raise RuntimeError(f"Loopback test gateway did not announce its port. See {log}")


def run_loopback_stages(repo, pack, output, env):
    dev = repo / "dev"
    log = output / "gateway.jsonl"
    with log.open("x", encoding="utf-8") as stream:
        gateway = subprocess.Popen(
            [sys.executable, "-B", dev / "tests/support_gateway.py", "--bind", "127.0.0.1", "--port", "0"],
            cwd=dev, env=env, stdout=stream, stderr=subprocess.STDOUT,
        )
        try:
            port = wait_for_port(gateway, log)
            gateway_env = env | {
                "LLM_BASE_URL": f"http://127.0.0.1:{port}/v1",
                "LLM_MODEL": "b05-http-test-model",
                "LLM_API_KEY": "b05-local-test-token",
                "LLM_USE_JSON_SCHEMA": "1",
                "LLM_TIMEOUT_SECONDS": "5",
            }
            for stage in RESULT_MODES:
                run_stage(repo, pack, output, stage, gateway_env)
        finally:
            if gateway.poll() is None:
                gateway.terminate()
                try:
                    gateway.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    gateway.kill()
                    gateway.wait()


def verify_trace(pack, output):
    trial = output / "trial"
    audit = read_json(trial / "request_cost.json")
    require(audit["verified"] is True and not audit["issues"], "Request audit did not pass")
    events = [
        json.loads(line)
        for line in (output / "gateway.jsonl").read_text(encoding="utf-8").splitlines()[1:]
    ]
    heldout_ids = {row["id"] for row in read_json(pack / "heldout_input/benchmark.json")["cases"]}
    seed_ids = {row["id"] for row in read_json(pack / "seed_input/benchmark.json")["cases"]}
    heldout_events = [event for event in events if event["case_id"] in heldout_ids]
    require({event["case_id"] for event in heldout_events} == heldout_ids, "Trace missed holdout cases")
    require(all(event["json_schema"] is True for event in events), "Trace has a request without JSON Schema")
    require(
        all(event["feedback"] is None and not event["incorrect_labels"] for event in heldout_events),
        "Holdout review payload contains reference feedback",
    )

    per_stage = {}
    for stage, mode in RESULT_MODES.items():
        result = read_json(trial / stage / mode / "benchmark_results.json")
        cases = result["cases"]
        expected_ids = seed_ids if stage == "seed" else heldout_ids
        require(
            len(cases) == len(expected_ids) and {case["id"] for case in cases} == expected_ids,
            f"{stage}: published cases differ from the frozen inputs",
        )
        require(result["gateway"] == "simulated_gateway", f"{stage}: missing simulated gateway provenance")
        phase = audit["phases"][stage]
        require(
            phase["started"] == phase["finished"] == phase["published"]["model_calls"]
            and phase["failed"] == phase["unknown_duration_count"] == 0,
            f"{stage}: incomplete or inconsistent request accounting",
        )
        per_stage[stage] = {"cases": len(cases), "local_http_requests": phase["started"]}
    total = sum(stage["local_http_requests"] for stage in per_stage.values())
    require(total == len(events), "Request audit and gateway trace counts differ")
    return total, per_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, help="new output directory outside this Git checkout")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    pack = repo / "docs/experiments/support_tickets_v1"
    env = child_environment()
    git = ["git", "--no-optional-locks", "-C", repo]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], env=env, encoding="utf-8").strip()
    source_status = subprocess.check_output(
        [*git, "status", "--porcelain=v1", "--untracked-files=all", "--", "dev", str(pack.relative_to(repo))],
        env=env, encoding="utf-8",
    ).splitlines()

    if args.out_dir is not None:
        output = args.out_dir.resolve()
        if output.is_relative_to(repo) or output.exists():
            parser.error("--out-dir must be a new directory outside the checkout")
        output.mkdir(parents=True)
    else:
        temporary = Path(tempfile.gettempdir()).resolve()
        if temporary.is_relative_to(repo):
            temporary = repo.parent
        output = Path(tempfile.mkdtemp(prefix="b05-civilian-http-", dir=temporary))
    print(f"Evidence: {output}", flush=True)

    manifest = read_json(pack / "manifest.json")
    require(manifest["task"] == "support-tickets", "Expected the civilian support-ticket task")
    require(
        {path.name for path in (pack / "heldout_input").iterdir()} == {"benchmark.json"},
        "Holdout input directory must contain only the benchmark",
    )
    verify_frozen_inputs(pack, manifest)
    run_loopback_stages(repo, pack, output, env)
    run_stage(repo, pack, output, "score", env)

    with (output / "request_cost.log").open("x", encoding="utf-8") as stream:
        subprocess.run(
            [sys.executable, "-B", pack / "request_cost.py", output / "trial"],
            cwd=repo, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=15,
        )
    total, per_stage = verify_trace(pack, output)
    verify_frozen_inputs(pack, manifest)

    with (output / "transport_acceptance.json").open("x", encoding="utf-8") as stream:
        json.dump({
            "candidate_commit": commit,
            "source_scope_status": source_status,
            "source": "simulated_gateway",
            "evidence_type": "scripted_gateway",
            "semantics": "scripted fixture responses, transport and audit acceptance",
            "local_http_requests": total,
            "external_model_requests": 0,
            "per_stage": per_stage,
            "offline_scoring": "passed",
            "request_cost_audit": "verified",
            "heldout_feedback_in_test_gateway_payloads": 0,
            "frozen_sha256_files_verified": len(manifest["sha256"]),
            "artifacts": {
                "gateway": "gateway.jsonl",
                "score": "trial/offline_score.json",
                "request_cost": "trial/request_cost.json",
            },
        }, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"{total} local HTTP requests. Offline score and request audit verified.", flush=True)


if __name__ == "__main__":
    main()
