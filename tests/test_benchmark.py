"""Offline policy selection, order sensitivity and report isolation."""

from decimal import Decimal
from http.client import HTTPConnection
import json
import sys
import threading
from unittest.mock import Mock

import pytest

from src import benchmark
from src.benchmark import BatchScore, evaluate_policies, run_benchmark
from src.server import create_server
from src.token_factory import TokenFactoryClient


def test_rotations_cover_every_start_and_match_tracked_report():
    report = run_benchmark()
    assert report == json.loads(benchmark.REPORT_PATH.read_bytes())
    runs = report["cascade_rotations"]
    assert len(runs) == report["rotation_count"] == 12
    assert [r["first_task"] for r in runs] == [t.task_id for t in benchmark.build_benchmark_tasks()]
    assert sum(r["passed"] for r in runs) == 144
    assert min(r["savings_vs_ultra_pct"] for r in runs) == 17.50
    assert max(r["savings_vs_ultra_pct"] for r in runs) == 30.89
    assert report["policy"]["bounds"]["cascade"] == {
        "max_cost_usd": "0.00919885", "min_passed": 12, "max_p95_ms": 530.0,
    }
    cascade = report["strategies"]["cascade"]
    assert cascade["unsafe_hops"] == 2
    assert cascade["blocked_unsafe"] == 0
    traces = report["sample_cascade_traces"]
    assert sum(Decimal(str(t["total_cost_usd"])) for t in traces) == Decimal(runs[0]["cost_usd"])
    assert sum(len(t["hops"]) for t in traces) == 20
    assert report["policy"]["cost_pass_frontier"] == ["always-nano", "always-lightning", "always-super", "cascade"]


@pytest.mark.parametrize(("budget", "p95", "expected"), [
    ("0.00919885", "530", "cascade"),
    ("0.00919884", "530", "always-super"),
    ("0.008", "530", "always-super"),
    ("0.01115070", "300", "always-ultra"),
    ("0.00191916", "78", "always-lightning"),
    ("0.00087816", "42", "always-nano"),
    ("0", "600", None),
    ("1", "41.99", None),
])
def test_constraints_apply_to_every_rotation_before_dominance(budget, p95, expected):
    policy = run_benchmark(budget_usd=Decimal(budget), max_p95_ms=Decimal(p95))["policy"]
    assert policy["recommended"] == expected
    assert bool(policy["cost_pass_frontier"]) == (expected is not None)


def test_equal_frontier_points_preserved_and_ties_break_by_latency_then_name():
    scores = {
        "slow": [BatchScore(9, Decimal(2), 50)],
        "b": [BatchScore(9, Decimal(2), 20)],
        "a": [BatchScore(9, Decimal(2), 20)],
        "inconsistent": [BatchScore(10, Decimal(1), 10), BatchScore(8, Decimal(2), 5)],
        "cheap": [BatchScore(7, Decimal(1), 5)],
    }
    policy = evaluate_policies(scores)
    assert policy["cost_pass_frontier"] == ["cheap", "a", "b", "slow"]
    assert policy["recommended"] == "a"


def test_nearest_rank_p95_includes_single_outlier():
    assert benchmark._percentile([500] + [10] * 11, 95) == 500
    assert benchmark._percentile([500] + [10] * 19, 95) == 10


@pytest.mark.parametrize("arg", ["-1", "NaN", "Infinity", "oops"])
def test_invalid_cli_limits_are_rejected(monkeypatch, arg):
    monkeypatch.setattr(sys, "argv", ["benchmark", "--budget-usd", arg])
    with pytest.raises(SystemExit) as exit_info:
        benchmark.main()
    assert exit_info.value.code == 2


def test_check_is_byte_exact_and_constraints_do_not_overwrite_report(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["benchmark", "--check"])
    benchmark.main()
    assert "byte-for-byte" in capsys.readouterr().out
    stale = Mock()
    stale.read_bytes.return_value = benchmark.REPORT_PATH.read_bytes().rstrip()
    monkeypatch.setattr(benchmark, "REPORT_PATH", stale)
    with pytest.raises(SystemExit):
        benchmark.main()
    monkeypatch.setattr(sys, "argv", ["benchmark", "--max-p95-ms", "300"])
    benchmark.main()
    assert json.loads(capsys.readouterr().out)["recommended"] == "always-ultra"
    stale.write_text.assert_not_called()


def test_live_gateway_report_reads_never_call_provider():
    class NoSpendClient(TokenFactoryClient):
        def complete(self, **kwargs):
            pytest.fail("report request attempted paid inference")

    client = NoSpendClient(force_offline=True)
    client.force_offline = False
    with create_server(port=0, client=client) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = HTTPConnection(*server.server_address, timeout=5)
        try:
            for path in ("/api/benchmark", "/api/export/report?format=json", "/api/export/report"):
                conn.request("HEAD", path)
                head = conn.getresponse()
                assert head.status == 200 and head.read() == b""
                conn.request("GET", path)
                response = conn.getresponse()
                raw = response.read()
                assert response.status == 200 and len(raw) == int(head.getheader("Content-Length"))
                if path == "/api/benchmark":
                    data = json.loads(raw)
                    assert data["mode"] == "offline-sim" and data["gateway_mode"] == "live-token-factory"
                elif path.endswith("json"):
                    data = json.loads(raw)
                    assert data["benchmark"]["rotation_count"] == 12
                    assert data["telemetry"]["requests_total"] == 0
                else:
                    assert b"Cost/pass frontier" in raw and b"$0.00919885" in raw
        finally:
            conn.close()
            server.shutdown()
            thread.join()
