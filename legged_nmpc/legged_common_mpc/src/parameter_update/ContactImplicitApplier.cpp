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

#include "legged_common_mpc/parameter_update/ContactImplicitApplier.h"

#include <array>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "ocs2_core/Types.h"
#include "ocs2_core/penalties/penalties/PenaltyBase.h"
#include "ocs2_core/soft_constraint/StateInputSoftConstraint.h"
#include "ocs2_core/soft_constraint/StateSoftConstraint.h"
#include "ocs2_oc/oc_problem/OptimalControlProblem.h"
#include "ocs2_sqp/SqpSolver.h"

#include "legged_common_mpc/common/ContactTermNames.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/MpcFormulationConfig.h"
#include "legged_common_mpc/config/model/ModelSettingsFromConfig.h"
#include "legged_common_mpc/constraint/ContactComplementarityConstraint.h"
#include "legged_common_mpc/constraint/ForceWeightedSlipConstraint.h"
#include "legged_common_mpc/constraint/GroundPenetrationConstraint.h"
#include "legged_common_mpc/parameter_update/HotUpdateTarget.h"
#include "legged_common_mpc/parameter_update/OcpTermUpdates.h"
#include "legged_common_mpc/reference_manager/SwitchedModelReferenceManager.h"

namespace ocs2::legged {

namespace {

// LINT.IfChange(contact_implicit_fields)
constexpr std::array<absl::string_view, 1> kFields = {
    "contact_implicit",
};
// LINT.ThenChange(//legged_nmpc/legged_mpc_config/task_file.proto)

/** Whether `ocp` carries any contact-implicit term of a foot of `contactNames`.
 */
bool carriesContactImplicitTerms(const OptimalControlProblem& ocp,
                                 absl::Span<const std::string> contactNames) {
  return carriesAnyFootTerm(*ocp.softConstraintPtr, contactNames,
                            [](absl::string_view footName) {
                              return contact_term::name(
                                  footName,
                                  contact_term::kContactComplementarity);
                            }) ||
         carriesAnyFootTerm(*ocp.softConstraintPtr, contactNames,
                            [](absl::string_view footName) {
                              return contact_term::name(
                                  footName,
                                  contact_term::kForceWeightedSlipName);
                            }) ||
         carriesAnyFootTerm(*ocp.stateSoftConstraintPtr, contactNames,
                            [](absl::string_view footName) {
                              return contact_term::name(
                                  footName, contact_term::kGroundPenetration);
                            });
}

}  // namespace

absl::Span<const absl::string_view> ContactImplicitApplier::staticFields() {
  return absl::MakeConstSpan(kFields);
}

void ContactImplicitApplier::apply(HotUpdateTarget& target) {
  if (!carriesContactImplicitTerms(target.runningProblem(),
                                   target.contactNames())) {
    return;
  }
  // The residual references and the weights, retuned live; checked as at
  // start-up, and refused as a whole, so that the terms never run on half of an
  // edit. The ground is not applied here: see beforeEverySolve().
  const ModelSettings::ContactImplicitConfig reloaded =
      contactImplicitFromConfig(target.task().contact_implicit);
  if (const absl::Status status = validateContactImplicitConfig(reloaded);
      !status.ok()) {
    target.reportNotApplied("contact_implicit", status);
    return;
  }
  const vector_t complementarityParams =
      (vector_t(1) << reloaded.complementarityWeight).finished();
  const vector_t slipParams = (vector_t(1) << reloaded.slipWeight).finished();
  // SquaredHingePenalty::setParameters takes (mu, delta); delta stays 0 so the
  // hinge's zero stays on the ground.
  const vector_t penetrationParams =
      (vector_t(kMuDeltaParameterCount) << reloaded.penetrationWeight, 0.0)
          .finished();
  for (OptimalControlProblem& ocp : target.problems()) {
    for (const std::string& footName : target.contactNames()) {
      updateTermIfPresent<StateInputSoftConstraint>(
          *ocp.softConstraintPtr,
          contact_term::name(footName, contact_term::kContactComplementarity),
          [&](StateInputSoftConstraint& softCon) {
            setPenaltyParameters(softCon, complementarityParams);
            ContactComplementarityConstraint& constraint =
                softCon.get<ContactComplementarityConstraint>();
            constraint.setScalePosContactRtSurfaceEwrtWorldZ(
                reloaded.scalePosContactRtSurfaceEwrtWorldZ);
            constraint.setGapSmoothing(reloaded.gapSmoothing);
          });
      updateTermIfPresent<StateInputSoftConstraint>(
          *ocp.softConstraintPtr,
          contact_term::name(footName, contact_term::kForceWeightedSlipName),
          [&](StateInputSoftConstraint& softCon) {
            setPenaltyParameters(softCon, slipParams);
            softCon.get<ForceWeightedSlipConstraint>().setSlipScales(
                reloaded.scaleLinvelContactRtWorldEwrtWorldXy,
                reloaded.scaleAngvelContactRtWorldEwrtWorldZ);
          });
      updateTermIfPresent<StateSoftConstraint>(
          *ocp.stateSoftConstraintPtr,
          contact_term::name(footName, contact_term::kGroundPenetration),
          [&](StateSoftConstraint& softCon) {
            setPenaltyParameters(softCon, penetrationParams);
          });
    }
  }
}

void ContactImplicitApplier::beforeEverySolve(
    SqpSolver& solver,
    const SwitchedModelReferenceManager* absl_nullable referenceManager) {
  if (referenceManager == nullptr) return;
  const scalar_t appliedPosSurfaceRtWorldEwrtWorldZ =
      referenceManager->getAppliedPosSurfaceRtWorldEwrtWorldZ();
  if (termsPosSurfaceRtWorldEwrtWorldZ_.has_value() &&
      *termsPosSurfaceRtWorldEwrtWorldZ_ ==
          appliedPosSurfaceRtWorldEwrtWorldZ) {
    return;
  }
  setContactImplicitTermsPosSurfaceRtWorldEwrtWorldZ(
      solver.getOcpDefinitions(), contactNames_,
      appliedPosSurfaceRtWorldEwrtWorldZ);
  termsPosSurfaceRtWorldEwrtWorldZ_ = appliedPosSurfaceRtWorldEwrtWorldZ;
}

void setContactImplicitTermsPosSurfaceRtWorldEwrtWorldZ(
    std::vector<OptimalControlProblem>& problems,
    absl::Span<const std::string> contactNames,
    scalar_t posSurfaceRtWorldEwrtWorldZ) {
  for (OptimalControlProblem& ocp : problems) {
    for (const std::string& footName : contactNames) {
      updateTermIfPresent<StateInputSoftConstraint>(
          *ocp.softConstraintPtr,
          contact_term::name(footName, contact_term::kContactComplementarity),
          [&](StateInputSoftConstraint& softCon) {
            softCon.get<ContactComplementarityConstraint>()
                .setPosSurfaceRtWorldEwrtWorldZ(posSurfaceRtWorldEwrtWorldZ);
          });
      updateTermIfPresent<StateSoftConstraint>(
          *ocp.stateSoftConstraintPtr,
          contact_term::name(footName, contact_term::kGroundPenetration),
          [&](StateSoftConstraint& softCon) {
            softCon.get<GroundPenetrationConstraint>()
                .setPosSurfaceRtWorldEwrtWorldZ(posSurfaceRtWorldEwrtWorldZ);
          });
    }
  }
}

}  // namespace ocs2::legged
