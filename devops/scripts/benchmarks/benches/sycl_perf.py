# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""SYCL Performance Tests suite: runs sycl/test-e2e/PerformanceTests with lit
and reports the PERF_RESULT lines the tests print."""

import json
import re
import sys
from pathlib import Path

from .base import Benchmark, Suite
from options import options
from utils.result import BenchmarkMetadata, Result
from utils.utils import run

# <repo>/devops/scripts/benchmarks/benches/sycl_perf.py
REPO_ROOT = Path(__file__).resolve().parents[4]
E2E_DIR = REPO_ROOT / "sycl" / "test-e2e"
TESTS_DIR = E2E_DIR / "PerformanceTests"
LIT = REPO_ROOT / "llvm" / "utils" / "lit" / "lit.py"

PERF_RESULT_RE = re.compile(r"PERF_RESULT (\{.*\})")


def parse_perf_results(output: str) -> list[dict]:
    return [json.loads(m.group(1)) for m in PERF_RESULT_RE.finditer(output)]


class SyclPerfSuite(Suite):
    def name(self) -> str:
        return "SYCL Performance Tests"

    def build_dir(self) -> Path:
        return Path(options.workdir) / "sycl-perf-tests-build"

    def setup(self) -> None:
        if not LIT.is_file():
            raise RuntimeError(f"{self.name()}: {LIT} not found")
        # Only generates lit.site.cfg.py; lit builds the tests itself.
        run(
            [
                "cmake",
                "-S",
                str(E2E_DIR),
                "-B",
                str(self.build_dir()),
                f"-DCMAKE_CXX_COMPILER={options.sycl}/bin/clang++",
                f"-DLLVM_LIT={LIT}",
            ],
            add_sycl=True,
        )

    def benchmarks(self) -> list[Benchmark]:
        return [
            SyclPerfBench(self, path.relative_to(TESTS_DIR).with_suffix("").as_posix())
            for path in sorted(TESTS_DIR.rglob("*.cpp"))
        ]

    def additional_metadata(self) -> dict[str, BenchmarkMetadata]:
        return {
            b.explicit_group(): BenchmarkMetadata(
                type="group", description=b.description(), tags=b.get_tags()
            )
            for b in self.benchmarks()
        }


class SyclPerfBench(Benchmark):
    """One test file; one Result per PERF_RESULT line it prints."""

    def __init__(self, suite: SyclPerfSuite, test_id: str):
        super().__init__(suite)
        self.test_id = test_id  # e.g. RunTime/aspect_queries
        self.results = None

    def name(self) -> str:
        return f"sycl_perf {self.test_id}"

    def display_name(self) -> str:
        # One test reports several results, all matched to this benchmark's
        # metadata by label prefix; no display name makes the dashboard title
        # each chart with the result's own label instead.
        return ""

    def enabled(self) -> bool:
        return options.sycl is not None

    def explicit_group(self) -> str:
        return self.test_id

    def description(self) -> str:
        return f"sycl/test-e2e/PerformanceTests/{self.test_id}.cpp"

    def get_tags(self) -> list[str]:
        return ["SYCL"]

    def traceable(self) -> bool:
        return False

    def run(
        self,
        env_vars,
        flamegraph_enabled: bool = False,
        force_trace: bool = False,
    ) -> list[Result]:
        # The harness already repeats every measurement and reports its median
        # and stddev, so the framework's iterations reuse the first lit run.
        if self.results is not None:
            return self.results

        env = {
            **(env_vars or {}),
            **options.extra_env_vars,
            "UR_ADAPTERS_FORCE_LOAD": Benchmark.get_adapter_full_path(),
        }
        command = [
            sys.executable,
            str(LIT),
            "-a",
            "--param",
            "enable-perf-tests=True",
            # lit truncates the output of a test to 10 KB by default, which
            # drops the PERF_RESULT lines after the limit.
            "--param",
            "output_limit=10000000",
            "--param",
            f"sycl_devices={options.ur_adapter}:gpu",
            # lit only passes the variables named here on to the tests.
            "--param",
            "extra_system_environment=" + ",".join(env),
            str(self.suite.build_dir() / "PerformanceTests" / f"{self.test_id}.cpp"),
        ]
        output = run(
            self.taskset_cmd() + command,
            env_vars=env,
            add_sycl=True,
            ld_library=options.extra_ld_libraries,
            # Fixed 1h timeout instead of --timeout, like the build steps of
            # other suites: one lit run builds the test and takes all of its
            # samples, so it runs much longer than a single benchmark run.
            timeout=60 * 60,
        ).stdout.decode()

        # Tests that lit skips (UNSUPPORTED, XFAIL) report no results.
        self.results = [
            Result(
                label=f"{self.name()} {r['name']}",
                value=r["value"],
                unit=r["unit"],
                stddev=r["stddev"],
                command=command,
                env=env,
            )
            for r in parse_perf_results(output)
        ]
        return self.results
