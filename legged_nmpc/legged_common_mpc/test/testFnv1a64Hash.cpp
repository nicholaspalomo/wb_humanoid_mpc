/******************************************************************************
Copyright (c) 2026, Nicholas Palomo. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
******************************************************************************/

#include "gtest/gtest.h"

#include "legged_common_mpc/common/Fnv1a64Hash.h"

namespace ocs2::legged {
namespace {

// Published FNV-1a 64 test vectors (draft-eastlake-fnv).
TEST(Fnv1a64Hash, MatchesThePublishedVectors) {
  EXPECT_EQ(Fnv1a64Hash().value(), 0xcbf29ce484222325ULL);
  Fnv1a64Hash letter;
  letter.addBytes("a");
  EXPECT_EQ(letter.value(), 0xaf63dc4c8601ec8cULL);
  Fnv1a64Hash word;
  word.addBytes("foobar");
  EXPECT_EQ(word.value(), 0x85944171f73967e8ULL);
}

TEST(Fnv1a64Hash, AddsAWordLeastSignificantOctetFirst) {
  Fnv1a64Hash fromWord;
  fromWord.addWord(0x0102030405060708ULL);
  Fnv1a64Hash fromBytes;
  fromBytes.addBytes("\x08\x07\x06\x05\x04\x03\x02\x01");
  EXPECT_EQ(fromWord.value(), fromBytes.value());
  EXPECT_EQ(fromWord.value(), 0x0c6d4496e17859d5ULL);
}

TEST(Fnv1a64Hash, AddsSuccessiveBytesAsOneStream) {
  Fnv1a64Hash split;
  split.addBytes("foo");
  split.addBytes("bar");
  Fnv1a64Hash whole;
  whole.addBytes("foobar");
  EXPECT_EQ(split.value(), whole.value());
}

}  // namespace
}  // namespace ocs2::legged
