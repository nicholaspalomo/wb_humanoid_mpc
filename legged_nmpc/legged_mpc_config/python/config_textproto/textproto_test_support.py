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


"""Helpers shared by the tests of textproto_document and textproto_save."""

from collections.abc import Sequence
from typing import Any

from config_textproto import textproto_document


def comments(text: str) -> list[str]:
    """Returns the comment tokens of `text`, in order.

    Args:
        text: The textproto.

    Returns:
        The text of every comment token.
    """
    return [
        token.text
        for token in textproto_document.tokenize(text)
        if token.kind == textproto_document.COMMENT
    ]


def common_affixes(old: str, new: str) -> tuple[int, int]:
    """Returns the lengths of the common prefix and suffix of two texts.

    Args:
        old: The text before an edit.
        new: The text after it.

    Returns:
        The length of the longest common prefix, and that of the longest common
        suffix that does not overlap it.
    """
    prefix = 0
    limit = min(len(old), len(new))
    while prefix < limit and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < limit - prefix
        and old[len(old) - 1 - suffix] == new[len(new) - 1 - suffix]
    ):
        suffix += 1
    return prefix, suffix


def sample(items: Sequence[Any], size: int) -> list[Any]:
    """Returns at most `size` of `items`, evenly spread, in order.

    Args:
        items: The items to sample.
        size: The most items returned.

    Returns:
        Every item when there are at most `size`, otherwise `size` of them.
    """
    if len(items) <= size:
        return list(items)
    return [items[index * len(items) // size] for index in range(size)]
