# Copyright (C) Codeplay Software Limited
#
# Licensed under the Apache License, Version 2.0 (the "License") with LLVM
# Exceptions; you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/uxlfoundation/oneapi-construction-kit/blob/main/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations
# under the License.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Python configuration file for lit."""

import os
import lit.formats
from lit.llvm import llvm_config


# Name of the test suite.
config.name = "LLVM"

# File extensions for testing.
config.suffixes = [".hlsl", ".ll"]

# The test format used to interpret tests.
config.test_format = lit.formats.ShTest(execute_external=False)

# The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

llvm_config.with_environment(
    "PATH", os.path.abspath(config.llvm_tools_dir), append_path=True
)

llvm_config.feature_config([("--assertion-mode", {"ON": "asserts"})])
