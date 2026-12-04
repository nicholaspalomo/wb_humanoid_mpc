# Copyright (c) 2026, Nicholas Palomo. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""CI's format check must run the formatters the dev container and its pre-commit hook run.

The job used to take `ubuntu-latest`'s clang-format and the newest black on PyPI. Either moving on (ubuntu-latest
changes Ubuntu release on 2026-10-19, black changes its stable style every year) makes CI reject code that the hook
formatted a minute earlier. So the job pins its versions, and its clang-format is the dev image's.
"""

import re
import unittest

from tools.python import repository_files


class CiFormatterVersionsTest(unittest.TestCase):
    def setUp(self):
        self.workflow = repository_files.read_repository_file(
            ".github/workflows/format_test.yml"
        )
        self.dockerfile = repository_files.read_repository_file(
            "docker/Dockerfile"
        )

    def test_the_runner_image_is_a_fixed_release(self):
        runs_on = re.search(
            r"^\s*runs-on:\s*(\S+)", self.workflow, re.MULTILINE
        )
        assert runs_on is not None, "the format job names no runner"
        self.assertRegex(runs_on.group(1), r"^ubuntu-\d+\.\d+$")

    def test_clang_format_is_the_dev_images_major_version(self):
        image = re.search(
            r"^ARG CLANG_FORMAT_VERSION=(\d+)\s*$",
            self.dockerfile,
            re.MULTILINE,
        )
        assert (
            image is not None
        ), "docker/Dockerfile no longer sets CLANG_FORMAT_VERSION"
        installed = re.findall(
            r"apt-get install -y clang-format(\S*)", self.workflow
        )
        self.assertEqual(installed, [f"-{image.group(1)}"])


if __name__ == "__main__":
    unittest.main()
