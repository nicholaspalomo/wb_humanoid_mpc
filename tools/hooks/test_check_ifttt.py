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

"""check_ifttt reads the directives outside Markdown code blocks and checks their blocks and targets."""

import os
import tempfile
import unittest
from unittest import mock

from tools.hooks import check_ifttt
from tools.hooks import repo_layout


class CheckIftttTest(unittest.TestCase):
    def setUp(self):
        # pylint: disable-next=consider-using-with  # The cleanup below deletes it.
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        patch = mock.patch.object(repo_layout, "REPO_ROOT", self.directory.name)
        patch.start()
        self.addCleanup(patch.stop)
        check_ifttt._LABEL_CACHE.clear()
        self.addCleanup(check_ifttt._LABEL_CACHE.clear)

    def write(self, path, content):
        with open(
            os.path.join(self.directory.name, path), "w", encoding="utf-8"
        ) as f:
            f.write(content)

    def test_a_block_whose_target_label_exists_passes(self):
        self.write(
            "a.sh", "# LINT.IfChange(x)\nA\n# LINT.ThenChange(//b.md:y)\n"
        )
        self.write(
            "b.md",
            "<!-- LINT.IfChange(y) -->\nB\n<!-- LINT.ThenChange(//a.sh:x) -->\n",
        )
        self.assertEqual(check_ifttt.check_file("a.sh"), [])
        self.assertEqual(check_ifttt.check_file("b.md"), [])

    def test_directives_in_markdown_code_blocks_are_examples(self):
        self.write(
            "a.sh", "# LINT.IfChange(x)\nA\n# LINT.ThenChange(//b.md:y)\n"
        )
        self.write("b.md", "```\n# LINT.IfChange(y)\n```\n# LINT.IfChange\n")
        self.assertEqual(
            check_ifttt.check_file("a.sh"),
            ["a.sh:3: target label not found '//b.md:y'"],
        )
        self.assertEqual(
            check_ifttt.check_file("b.md"),
            ["b.md:4: LINT.IfChange without matching LINT.ThenChange"],
        )

    def test_a_missing_file_has_no_errors(self):
        self.assertEqual(check_ifttt.check_file("absent.sh"), [])


if __name__ == "__main__":
    unittest.main()
