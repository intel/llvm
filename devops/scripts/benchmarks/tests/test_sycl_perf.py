# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import os
import sys
import unittest

sys.path.append(f"{os.path.dirname(__file__)}/../")
from benches.sycl_perf import parse_perf_results

# What `lit -a` prints for a test using perf_harness.hpp and perf_compile.py.
LIT_OUTPUT = r"""
# executed command: env ONEAPI_DEVICE_SELECTOR=level_zero:gpu /tmp/t.out
# .---command stdout------------
# | PERF_RESULT {"name":"op \"a\", rounding=force","unit":"ns","value":2.5,"stddev":0.1,"min":2.4,"reps":10}
# `-----------------------------
PERF_RESULT {"name": "core.hpp, full build", "unit": "s", "value": 3.7, "stddev": 0.01, "min": 3.6, "reps": 10}
PERF_RESULT is mentioned here without a result
"""


class TestParsePerfResults(unittest.TestCase):
    def test_parse(self):
        results = parse_perf_results(LIT_OUTPUT)
        self.assertEqual(
            [(r["name"], r["unit"], r["value"], r["stddev"]) for r in results],
            [
                ('op "a", rounding=force', "ns", 2.5, 0.1),
                ("core.hpp, full build", "s", 3.7, 0.01),
            ],
        )


if __name__ == "__main__":
    unittest.main()
