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

#include <random>

#include "Eigen/Core"
#include "ocs2_core/Types.h"

namespace ocs2::legged {

/** Returns a vector of `size` entries uniform in [-1, 1], drawn from
 * `generator`. */
inline vector_t randomVector(Eigen::Index size, std::mt19937& generator) {
  std::uniform_real_distribution<scalar_t> distribution(-1.0, 1.0);
  vector_t vector(size);
  for (Eigen::Index i = 0; i < size; ++i) vector(i) = distribution(generator);
  return vector;
}

/** Returns a dense symmetric positive definite `size` x `size` matrix, A A' + I
 * with the columns of A from randomVector(), symmetric bit for bit as the
 * converted task-file weights are. */
inline matrix_t randomWeights(Eigen::Index size, std::mt19937& generator) {
  matrix_t a(size, size);
  for (Eigen::Index col = 0; col < size; ++col) {
    a.col(col) = randomVector(size, generator);
  }
  const matrix_t weights = a * a.transpose() + matrix_t::Identity(size, size);
  return 0.5 * (weights + weights.transpose());
}

}  // namespace ocs2::legged
