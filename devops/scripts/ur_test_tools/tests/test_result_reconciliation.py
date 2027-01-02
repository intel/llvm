"""Tests for parsing and reconciling LIT test results."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from contextlib import contextmanager
from pathlib import Path
import os

from devops.scripts.ur_test_tools.models.test_results import TestStatus
from devops.scripts.ur_test_tools.parsers.parser_models import (
    ParsedLogData,
    ParsedTestObservation,
    ParsedXMLData,
)
from devops.scripts.ur_test_tools.parsers.log_parser import LITLogParser, read_log_file
from devops.scripts.ur_test_tools.parsers.stats_parser import parse_statistics
from devops.scripts.ur_test_tools.parsers.xml_parser import JUnitXMLParser
from devops.scripts.ur_test_tools.reconciliation import reconcile_test_results
from devops.scripts.ur_test_tools.result_builder import build_test_run_result
from devops.scripts.ur_test_tools.summary_generator import SummaryReporter
from devops.scripts.ur_test_tools.validation.path_validator import PathValidator


@contextmanager
def temporary_cwd(path):
    previous_cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous_cwd)


def _count_by_status(result, status):
    return sum(1 for test in result.tests if test.status == status)


class JUnitXMLParserTest(unittest.TestCase):
    def test_recovers_lit_statuses_from_skipped_messages(self):
        xml = """\
<testsuites>
  <testsuite name="suite" tests="5">
    <testcase classname="Suite.path" name="excluded.cpp">
      <skipped message="Test not selected (--filter, --max-tests)"/>
    </testcase>
    <testcase classname="Suite.path" name="interrupted.cpp">
      <skipped message="User interrupt"/>
    </testcase>
    <testcase classname="Suite.path" name="missing-feature.cpp">
      <skipped message="Missing required feature(s): gpu"/>
    </testcase>
    <testcase classname="Suite.path" name="unsupported.cpp">
      <skipped message="Unsupported configuration"/>
    </testcase>
    <testcase classname="Suite.path" name="framework-skipped.cpp">
      <skipped message="Disabled by test framework"/>
    </testcase>
  </testsuite>
</testsuites>
"""
        with tempfile.TemporaryDirectory() as directory:
            xml_path = Path(directory) / "results.xml"
            xml_path.write_text(xml, encoding="utf-8")
            result = JUnitXMLParser(str(xml_path)).parse_to_observations()

        self.assertEqual(
            [test.status for test in result.tests],
            [
                TestStatus.EXCLUDED,
                TestStatus.SKIPPED,
                TestStatus.UNSUPPORTED,
                TestStatus.UNSUPPORTED,
                TestStatus.SKIPPED,
            ],
        )
        self.assertEqual(result.tests[0].name, "Suite :: path/excluded.cpp")

    def test_formats_test_at_suite_root(self):
        xml = """\
<testsuites>
  <testsuite name="Suite" tests="1">
    <testcase classname="Suite.Suite" name="root.cpp"/>
  </testsuite>
</testsuites>
"""
        with tempfile.TemporaryDirectory() as directory:
            xml_path = Path(directory) / "results.xml"
            xml_path.write_text(xml, encoding="utf-8")
            result = JUnitXMLParser(str(xml_path)).parse_to_observations()

        self.assertEqual(result.tests[0].name, "Suite :: root.cpp")

    def test_formats_unified_runtime_names(self):
        xml = """\
<testsuites>
    <testsuite name="Unified Runtime" tests="2">
        <testcase classname="Unified Runtime.conformance/urContext" name="test.cpp"/>
        <testcase classname="Unified Runtime.adapters/level_zero" name="event.cpp"/>
    </testsuite>
</testsuites>
"""
        with tempfile.TemporaryDirectory() as directory:
            xml_path = Path(directory) / "results.xml"
            xml_path.write_text(xml, encoding="utf-8")
            result = JUnitXMLParser(str(xml_path)).parse_to_observations()

        self.assertEqual(
            [test.name for test in result.tests],
            [
                "Unified Runtime :: conformance/urContext/test.cpp",
                "Unified Runtime :: adapters/level_zero/event.cpp",
            ],
        )


class LITLogParserTest(unittest.TestCase):
    def test_read_log_file_wraps_stat_oserror(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.log"
            with self.assertRaisesRegex(OSError, "Cannot read log file"):
                read_log_file(str(missing_path))

    def test_extract_failed_test_names_strips_detail_and_counts(self):
        lines = [
            "FAIL: SYCL :: Scheduler/foo.cpp (12 of 34)\n",
            "******************** TEST 'SYCL :: Scheduler/foo.cpp' FAILED ********************\n",
            "Exit Code: 1\n",
            "\n",
            "TIMEOUT: SYCL :: USM/bar.cpp (13 of 34)\n",
            "******************** TEST 'SYCL :: USM/bar.cpp' FAILED ********************\n",
        ]

        names = LITLogParser(lines).extract_failed_test_names()

        self.assertEqual(names, ["SYCL :: Scheduler/foo.cpp", "SYCL :: USM/bar.cpp"])

    def test_parses_all_builtin_statuses(self):
        categories = [
            ("Passed", TestStatus.PASS),
            ("Passed With Retry", TestStatus.FLAKYPASS),
            ("Passed After Update", TestStatus.FIXED),
            ("Expectedly Failed", TestStatus.XFAIL),
            ("Unexpectedly Passed", TestStatus.XPASS),
            ("Failed", TestStatus.FAIL),
            ("Unresolved", TestStatus.UNRESOLVED),
            ("Unsupported", TestStatus.UNSUPPORTED),
            ("Timed Out", TestStatus.TIMEOUT),
            ("Skipped", TestStatus.SKIPPED),
            ("Excluded", TestStatus.EXCLUDED),
        ]
        lines = []
        for index, (label, _) in enumerate(categories):
            lines.extend([f"{label} Tests (1):\n", f"suite :: test-{index}\n", "\n"])

        result = LITLogParser(lines).parse_to_observations()

        self.assertEqual(
            [test.status for test in result.tests],
            [status for _, status in categories],
        )
        self.assertEqual(
            result.declared_counts,
            {status: 1 for _, status in categories},
        )

    def test_warns_about_unknown_category(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = LITLogParser(
                ["New Fancy Tests (1):\n", "suite :: test\n", "\n"]
            ).parse_to_observations()

        self.assertEqual(result.tests, [])
        self.assertIn("Unknown test category 'New Fancy'", stderr.getvalue())

    def test_parses_statistics_by_exact_label(self):
        result = parse_statistics(
            [
                "Total Discovered Tests: 5\n",
                "  Passed: 2\n",
                "  Unexpectedly Passed: 3\n",
            ]
        )

        self.assertEqual(result["Total Discovered"], 5)
        self.assertEqual(result["Passed"], 2)
        self.assertEqual(result["Unexpectedly Passed"], 3)

    def test_sums_repeated_statistics_labels(self):
        result = parse_statistics(["  Passed: 2\n", "  Passed: 3\n"])

        self.assertEqual(result["Passed"], 5)

    def test_extracts_time_summary_with_lit_count_suffix(self):
        # lit appends a dynamic "(N of M)"/"(N)" suffix to these headers.
        lines = [
            "Slowest Tests (20 of 2022):\n",
            "-" * 70 + "\n",
            "41.86s: SYCL :: WorkGroupMemory/basic_usage.cpp\n",
            "\n",
            "Test Times (2022):\n",
            "-" * 70 + "\n",
            "[40.0s,42.0s) :: [] :: [   1/2022]\n",
            "-" * 70 + "\n",
        ]

        slowest, histogram = LITLogParser(lines).extract_time_summary()

        self.assertEqual(slowest, ["41.86s: SYCL :: WorkGroupMemory/basic_usage.cpp"])
        self.assertEqual(
            histogram,
            ["[40.0s,42.0s) :: [] :: [   1/2022]", "-" * 70],
        )

    def test_error_details_stop_at_lit_count_suffixed_slowest_header(self):
        lines = [
            "FAIL: Suite :: test.cpp (1 of 1)\n",
            "some failure output\n",
            "Slowest Tests (1 of 1):\n",
            "0.10s: Suite :: test.cpp\n",
        ]

        details = LITLogParser(lines).extract_error_details()

        self.assertEqual(
            details, ["FAIL: Suite :: test.cpp (1 of 1)\n", "some failure output\n"]
        )

    def test_sums_repeated_category_counts(self):
        lines = [
            "Passed Tests (1):\n",
            "suite :: first\n",
            "\n",
            "Passed Tests (1):\n",
            "suite :: second\n",
            "\n",
        ]

        result = LITLogParser(lines).parse_to_observations()

        self.assertEqual(result.declared_counts[TestStatus.PASS], 2)
        self.assertEqual(len(result.tests), 2)


class ReconcileTestResultsTest(unittest.TestCase):
    def test_complete_log_category_takes_precedence_over_xml(self):
        log_data = ParsedLogData(
            tests=[
                ParsedTestObservation("Suite :: pass.cpp", TestStatus.PASS),
                ParsedTestObservation(
                    "Suite :: unsupported.cpp", TestStatus.UNSUPPORTED
                ),
            ],
            declared_counts={TestStatus.PASS: 1, TestStatus.UNSUPPORTED: 1},
        )
        xml_data = ParsedXMLData(
            tests=[
                ParsedTestObservation("Suite.pass.cpp", TestStatus.PASS),
                ParsedTestObservation("Suite.unsupported.cpp", TestStatus.UNSUPPORTED),
                ParsedTestObservation("Suite.skipped.cpp", TestStatus.SKIPPED),
                ParsedTestObservation("Suite.excluded.cpp", TestStatus.EXCLUDED),
            ]
        )

        result = reconcile_test_results(log_data, xml_data)

        self.assertEqual(_count_by_status(result, TestStatus.PASS), 1)
        self.assertEqual(_count_by_status(result, TestStatus.UNSUPPORTED), 1)
        self.assertEqual(_count_by_status(result, TestStatus.SKIPPED), 1)
        self.assertEqual(_count_by_status(result, TestStatus.EXCLUDED), 1)

    def test_xml_does_not_guess_ambiguous_status(self):
        log_data = ParsedLogData(tests=[], declared_counts={TestStatus.PASS: 1})
        xml_data = ParsedXMLData(
            tests=[ParsedTestObservation("Suite :: pass.cpp", TestStatus.PASS)]
        )

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = reconcile_test_results(log_data, xml_data)

        self.assertEqual(result.tests, [])
        self.assertIn("Count mismatch for PASS", stderr.getvalue())

    def test_xml_fills_in_unambiguous_status(self):
        xml_data = ParsedXMLData(
            tests=[
                ParsedTestObservation("Suite :: unsupported", TestStatus.UNSUPPORTED)
            ]
        )

        result = reconcile_test_results(ParsedLogData(), xml_data)

        self.assertEqual(_count_by_status(result, TestStatus.UNSUPPORTED), 1)

    def test_log_status_takes_precedence_and_xml_provides_duration(self):
        statuses = [
            TestStatus.XFAIL,
            TestStatus.XPASS,
            TestStatus.FLAKYPASS,
            TestStatus.FIXED,
        ]
        log_data = ParsedLogData(
            tests=[
                ParsedTestObservation(f"Suite :: test-{index}", status)
                for index, status in enumerate(statuses)
            ],
            declared_counts={status: 1 for status in statuses},
        )
        xml_data = ParsedXMLData(
            tests=[
                ParsedTestObservation(
                    f"Suite :: test-{index}", TestStatus.PASS, 123.4 + index
                )
                for index in range(len(statuses))
            ]
        )

        result = reconcile_test_results(log_data, xml_data)

        self.assertEqual([test.status for test in result.tests], statuses)
        self.assertEqual(result.tests[0].duration_ms, 123.4)

    def test_unified_runtime_xml_name_matches_log_for_duration(self):
        log_data = ParsedLogData(
            tests=[
                ParsedTestObservation(
                    "Unified Runtime :: adapters/level_zero/event.cpp",
                    TestStatus.PASS,
                )
            ],
            declared_counts={TestStatus.PASS: 1},
        )
        xml_data = ParsedXMLData(
            tests=[
                ParsedTestObservation(
                    "Unified Runtime :: adapters/level_zero/event.cpp",
                    TestStatus.PASS,
                    250.0,
                )
            ]
        )

        result = reconcile_test_results(log_data, xml_data)

        self.assertEqual(result.tests[0].duration_ms, 250.0)

    def test_warns_about_duplicate_test_names(self):
        log_data = ParsedLogData(
            tests=[
                ParsedTestObservation("Suite :: duplicate", TestStatus.PASS),
                ParsedTestObservation("Suite :: duplicate", TestStatus.PASS),
            ],
            declared_counts={TestStatus.PASS: 2},
        )
        stderr = io.StringIO()

        with redirect_stderr(stderr):
            result = reconcile_test_results(log_data)

        self.assertEqual(len(result.tests), 2)
        self.assertIn("Duplicate test name in log", stderr.getvalue())

    def test_warns_about_statistics_count_mismatch(self):
        log_data = ParsedLogData(
            tests=[ParsedTestObservation("Suite :: pass", TestStatus.PASS)],
            statistics={"Passed": 2},
        )
        stderr = io.StringIO()

        with redirect_stderr(stderr):
            reconcile_test_results(log_data)

        self.assertIn(
            "Count mismatch for PASS: statistics 2, found 1", stderr.getvalue()
        )

    def test_warns_about_unknown_status_statistic(self):
        log_data = ParsedLogData(statistics={"New Fancy": 1})
        stderr = io.StringIO()

        with redirect_stderr(stderr):
            reconcile_test_results(log_data)

        self.assertIn("Unknown test statistic 'New Fancy'", stderr.getvalue())

    def test_validates_total_discovered_of_zero(self):
        log_data = ParsedLogData(
            tests=[ParsedTestObservation("Suite :: pass", TestStatus.PASS)],
            statistics={"Total Discovered": 0},
        )
        stderr = io.StringIO()

        with redirect_stderr(stderr):
            reconcile_test_results(log_data)

        self.assertIn("Total test mismatch: declared 0, found 1", stderr.getvalue())


class SummaryReporterTest(unittest.TestCase):
    def test_displays_skipped_and_unsupported_separately(self):
        lines = [
            "Skipped Tests (2):\n",
            "suite :: skipped-1\n",
            "suite :: skipped-2\n",
            "\n",
            "Unsupported Tests (3):\n",
            "suite :: unsupported-1\n",
            "suite :: unsupported-2\n",
            "suite :: unsupported-3\n",
            "\n",
            "Total Discovered Tests: 5\n",
            "  Skipped: 2\n",
            "  Unsupported: 3\n",
            "Testing Time: 1.25s\n",
        ]
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            result = build_test_run_result(lines)
            SummaryReporter(result).generate()

        output = stdout.getvalue()
        self.assertIn("::group::Skipped (2)", output)
        self.assertIn("::group::Unsupported (3)", output)
        self.assertIn("  Skipped: 2", output)
        self.assertIn("  Unsupported: 3", output)
        self.assertIn("Testing Time: 1.25s", output)

    def test_step_summary_reports_counts_only_no_test_names(self):
        lines = [
            "Failed Tests (1):\n",
            "suite :: fail.cpp\n",
            "\n",
            "Passed Tests (2):\n",
            "suite :: pass-1.cpp\n",
            "suite :: pass-2.cpp\n",
            "\n",
            "Unsupported Tests (1):\n",
            "suite :: unsupported.cpp\n",
            "\n",
            "Total Discovered Tests: 4\n",
            "  Failed: 1\n",
            "  Passed: 2\n",
            "  Unsupported: 1\n",
            "Testing Time: 1.50s\n",
        ]
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            result = build_test_run_result(lines)
            SummaryReporter(result).generate_github_step_summary()

        output = stdout.getvalue()
        # $GITHUB_STEP_SUMMARY has a 1MB cap, so only counts are reported,
        # never the individual test names (those stay in the job log).
        self.assertNotIn("suite :: fail.cpp", output)
        self.assertNotIn("suite :: pass-1.cpp", output)
        self.assertNotIn("suite :: pass-2.cpp", output)
        self.assertNotIn("suite :: unsupported.cpp", output)
        self.assertIn("Testing Time: 1.50s", output)
        self.assertIn("Total Discovered Tests: 4", output)
        self.assertIn("Failed", output)
        self.assertIn("Passed", output)
        self.assertIn("Unsupported", output)
        self.assertIn("(25.00%)", output)
        self.assertIn("(50.00%)", output)

    def test_step_summary_stays_small_for_large_test_suites(self):
        lines = ["Failed Tests (60):\n"]
        lines.extend(f"suite :: fail-{i}.cpp\n" for i in range(60))
        lines.append("\n")
        lines.append("Total Discovered Tests: 60\n")

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            result = build_test_run_result(lines)
            SummaryReporter(result).generate_github_step_summary()

        output = stdout.getvalue()
        self.assertNotIn("suite :: fail-0.cpp", output)
        self.assertNotIn("suite :: fail-59.cpp", output)
        self.assertIn("Total Discovered Tests: 60", output)


class PathValidatorTest(unittest.TestCase):
    def test_validates_build_dir_relative_to_workspace_not_cwd(self):
        with tempfile.TemporaryDirectory() as workspace:
            (Path(workspace) / "build").mkdir()
            with tempfile.TemporaryDirectory() as other_directory:
                with temporary_cwd(other_directory):
                    self.assertTrue(
                        PathValidator.validate_build_dir("build", workspace)
                    )

    def test_rejects_build_dir_escaping_workspace(self):
        with tempfile.TemporaryDirectory() as workspace:
            self.assertFalse(PathValidator.validate_build_dir("../outside", workspace))

    def test_rejects_absolute_build_dir(self):
        with tempfile.TemporaryDirectory() as workspace:
            self.assertFalse(PathValidator.validate_build_dir("/etc/passwd", workspace))

    def test_does_not_reject_dotted_name_without_traversal(self):
        with tempfile.TemporaryDirectory() as workspace:
            (Path(workspace) / "my..build").mkdir()
            self.assertTrue(PathValidator.validate_build_dir("my..build", workspace))


if __name__ == "__main__":
    unittest.main()
