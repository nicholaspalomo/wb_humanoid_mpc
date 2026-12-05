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

"""Repository files for a test, from the Bazel runfiles when run by Bazel and from the source tree otherwise."""

import os


def repository_file(relative_path: str) -> str:
    """The path of a repository file.

    Args:
      relative_path: The file's path relative to the repository root.

    Returns:
      The file in the Bazel runfiles (`$TEST_SRCDIR/_main`) when it is there, otherwise the file in the source tree
      this module is in.

    Raises:
      FileNotFoundError: The file is in neither.
    """
    roots = []
    if "TEST_SRCDIR" in os.environ:
        roots.append(os.path.join(os.environ["TEST_SRCDIR"], "_main"))
    roots.append(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    )
    for root in roots:
        candidate = os.path.join(root, relative_path)
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(relative_path)


def read_repository_file(relative_path: str) -> str:
    """The content of a repository file (repository_file())."""
    with open(repository_file(relative_path), encoding="utf-8") as f:
        return f.read()


def source_tree_root() -> str:
    """The checkout's root, for a test that has to see every file of the tree, not only its own data.

    Bazel's runfiles contain only a test's data, as links to the source files, so the checkout is where the link of
    MODULE.bazel points; the test needs `//:MODULE.bazel` in its `data`. Outside Bazel it is the tree this file is in.

    Returns:
      The absolute path of the checkout's root.
    """
    return os.path.dirname(os.path.realpath(repository_file("MODULE.bazel")))
