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

#pragma once

#include <climits>
#include <cstdint>

#include "absl/strings/string_view.h"

#include "nproto/Fnv1a64Constants.h"

namespace ocs2::legged {

/**
 * Accumulates an FNV-1a 64 hash (nproto/Fnv1a64Constants.h): the fingerprints
 * and cache keys of this library that must be the same across processes and
 * builds, which absl::Hash deliberately is not. Add words and bytes in a fixed
 * order, then read value(). Each caller decides how to frame its fields (where
 * a length goes), and that order is part of its persisted fingerprint.
 *
 * Not thread-safe.
 */
class Fnv1a64Hash {
 public:
  Fnv1a64Hash() = default;
  Fnv1a64Hash(const Fnv1a64Hash&) = default;
  Fnv1a64Hash& operator=(const Fnv1a64Hash&) = default;
  Fnv1a64Hash(Fnv1a64Hash&&) noexcept = default;
  Fnv1a64Hash& operator=(Fnv1a64Hash&&) noexcept = default;
  ~Fnv1a64Hash() = default;

  /** Folds in `word` as its nproto::kFnvWordOctets octets, the least
   * significant first. */
  void addWord(uint64_t word) {
    for (int octet = 0; octet < nproto::kFnvWordOctets; ++octet) {
      addOctet((word >> (CHAR_BIT * octet)) & nproto::kFnvOctetMask);
    }
  }

  /** Folds in the bytes of `bytes` in order, without their length. */
  void addBytes(absl::string_view bytes) {
    for (const char character : bytes) {
      addOctet(static_cast<uint64_t>(static_cast<unsigned char>(character)));
    }
  }

  uint64_t value() const { return hash_; }

 private:
  /** Folds in one octet, `octet` < 256. */
  void addOctet(uint64_t octet) {
    hash_ ^= octet;
    hash_ *= nproto::kFnvPrime;
  }

  uint64_t hash_ = nproto::kFnvOffsetBasis;
};

}  // namespace ocs2::legged
