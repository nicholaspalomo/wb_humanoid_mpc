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

#include <string>

#include "absl/strings/string_view.h"
#include "gtest/gtest.h"

#include "legged_multi_contact/stability/StabilityCertifier.h"
#include "legged_multi_contact/stability/certifier_report.nproto.h"

namespace ocs2::legged::multi_contact {
namespace {

/** A knot of a report at `time` [s] that passes. */
config::CertifierReport::Knot passingKnot(double time) {
  config::CertifierReport::Knot knot;
  knot.time = time;
  knot.passed = true;
  knot.active_contacts = {"l_foot", "r_foot"};
  return knot;
}

/** A knot of a report at `time` [s] that fails with `failure` and "torque". */
config::CertifierReport::Knot failingKnot(double time,
                                          absl::string_view failure) {
  config::CertifierReport::Knot knot = passingKnot(time);
  knot.passed = false;
  knot.failures = {std::string(failure), "torque"};
  return knot;
}

TEST(FirstFailingKnots, AReportWithoutAFailureSaysSo) {
  config::CertifierReport report;
  report.knots = {passingKnot(/*time=*/0.0), passingKnot(/*time=*/0.1)};
  EXPECT_EQ(firstFailingKnots(report), "no knot fails");
  EXPECT_EQ(firstFailingKnots(config::CertifierReport()), "no knot fails");
}

TEST(FirstFailingKnots, NamesTheFirstThreeFailingKnots) {
  config::CertifierReport report;
  report.knots = {passingKnot(/*time=*/0.0),
                  failingKnot(/*time=*/0.1, /*failure=*/"static"),
                  failingKnot(/*time=*/0.2, /*failure=*/"cone"),
                  passingKnot(/*time=*/0.3),
                  failingKnot(/*time=*/0.4, /*failure=*/"a"),
                  failingKnot(/*time=*/0.5, /*failure=*/"b")};
  EXPECT_EQ(firstFailingKnots(report),
            "knot 1, t = 0.100 s [l_foot, r_foot]: static; torque | "
            "knot 2, t = 0.200 s [l_foot, r_foot]: cone; torque | "
            "knot 4, t = 0.400 s [l_foot, r_foot]: a; torque");
}

}  // namespace
}  // namespace ocs2::legged::multi_contact
