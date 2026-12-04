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

#include "pinocchio/fwd.hpp"  // forward declarations must be included first.

#include <cstddef>
#include <memory>
#include <ostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "gtest/gtest.h"
#include "ocs2_core/Types.h"
#include "ocs2_pinocchio_interface/PinocchioInterface.h"
#include "pinocchio/algorithm/aba.hpp"
#include "pinocchio/algorithm/centroidal.hpp"
#include "pinocchio/algorithm/crba.hpp"
#include "pinocchio/algorithm/frames.hpp"
#include "pinocchio/algorithm/kinematics.hpp"
#include "pinocchio/algorithm/rnea.hpp"
#include "pinocchio/multibody/fwd.hpp"
#include "pinocchio/spatial/fwd.hpp"

#include "legged_common_mpc/common/ContactArray.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/pinocchio_model/DynamicsHelperFunctions.h"
#include "legged_common_mpc/pinocchio_model/RealtimeRigidBodyDynamics.h"
#include "legged_common_mpc/pinocchio_model/createPinocchioModel.h"
#include "robot_core/ResourcePaths.h"
#include "robot_runtime/robot_realtime/test/AllocationCounter.h"

/*
 * RealtimeRigidBodyDynamics runs Pinocchio on a twin of the MPC model with a
 * FreeFlyer root in place of its Composite(Translation, Spherical) one, in the
 * MPC model's coordinates. Every result is checked against the MPC model
 * itself, which shares nothing with the twin but the URDF: the frame
 * placements, the generalized gravity, the centroidal momentum of
 * computeCentroidalMap(), the joint torques of computeJointTorques() and
 * computeBaseHeldJointTorques(), and, independently of both, Pinocchio's ABA
 * and RNEA with the contact wrenches as external forces - with the base free,
 * the free-base joint torques give back the joint accelerations, and there
 * RNEA needs no base wrench and gives the joint torques. Random
 * configurations (attitude included), velocities, joint accelerations and
 * wrenches, on the whole-body and the centroidal G1, the same object reused so
 * that a workspace left over from one call cannot reach the next. And none of
 * its functions allocates, which is what it is for.
 */

namespace ocs2::legged {
namespace {

/** An MPC package of the G1: its task file and the robot's URDF, by their paths
 * in the repository. */
struct MpcPackage {
  const char* absl_nonnull name;
  const char* absl_nonnull taskFile;
  const char* absl_nonnull urdfFile;
};

void PrintTo(const MpcPackage& package, std::ostream* absl_nonnull os) {
  *os << package.name;
}

constexpr MpcPackage kPackages[] = {
    {.name = "g1_wb_mpc",
     .taskFile = "robot_models/unitree_g1/g1_wb_mpc/config/mpc/task.textproto",
     .urdfFile = "robot_models/unitree_g1/g1_description/urdf/g1_29dof.urdf"},
    {.name = "g1_centroidal_mpc",
     .taskFile =
         "robot_models/unitree_g1/g1_centroidal_mpc/config/mpc/task.textproto",
     .urdfFile = "robot_models/unitree_g1/g1_description/urdf/g1_29dof.urdf"},
};

/** The external forces of RNEA, one per joint, in the joint's local frame. */
using ForceVector = std::vector<pinocchio::Force>;

/** The external forces of RNEA for world-frame wrenches at the origins of the
 * contact frames `frames`, after kinematics. */
ForceVector computeWrenchLinksEwrtLink(
    const pinocchio::Model& model,
    const pinocchio::Data& data,
    const ContactArray<pinocchio::FrameIndex>& frames,
    const ContactArray<vector6_t>& wrenchContactsEwrtWorld) {
  ForceVector wrenchLinksEwrtLink(model.njoints, pinocchio::Force::Zero());
  for (size_t i = 0; i < frames.size(); ++i) {
    const pinocchio::Frame& frame = model.frames[frames[i]];
    const matrix3_t rotmatContactRtWorld = data.oMf[frames[i]].rotation();
    // The wrench in the frame's own axes, about its origin, then in the parent
    // joint's frame.
    const pinocchio::Force wrenchContactEwrtContact(
        rotmatContactRtWorld.transpose() * wrenchContactsEwrtWorld[i].head<3>(),
        rotmatContactRtWorld.transpose() *
            wrenchContactsEwrtWorld[i].tail<3>());
    wrenchLinksEwrtLink[frame.parentJoint] +=
        frame.placement.act(wrenchContactEwrtContact);
  }
  return wrenchLinksEwrtLink;
}

/** A random state of the MPC model: q with a unit quaternion, v, joint
 * accelerations and contact wrenches. */
struct Sample {
  vector_t q;
  vector_t v;
  vector_t qddJoints;
  ContactArray<vector6_t> wrenchContactsEwrtWorld;
};

/** A random sample with `numContacts` wrenches, of which the first
 * `numPointContacts` have a zero moment (point contacts). */
Sample randomSample(const pinocchio::Model& model,
                    std::mt19937& generator,
                    size_t numContacts = 2,
                    size_t numPointContacts = 0) {
  std::normal_distribution<scalar_t> normal(0.0, 1.0);
  Sample sample;
  sample.q.resize(model.nq);
  for (Eigen::Index i = 0; i < sample.q.size(); ++i) {
    sample.q(i) = 0.5 * normal(generator);
  }
  sample.q.segment<4>(3).normalize();  // (x, y, z, w)
  sample.v.resize(model.nv);
  for (Eigen::Index i = 0; i < sample.v.size(); ++i) {
    sample.v(i) = normal(generator);
  }
  sample.qddJoints.resize(model.nv - 6);
  for (Eigen::Index i = 0; i < sample.qddJoints.size(); ++i) {
    sample.qddJoints(i) = 3.0 * normal(generator);
  }
  sample.wrenchContactsEwrtWorld.assign(numContacts, vector6_t::Zero());
  for (size_t contact = 0; contact < numContacts; ++contact) {
    vector6_t& wrenchContactEwrtWorld = sample.wrenchContactsEwrtWorld[contact];
    for (Eigen::Index i = 0; i < wrenchContactEwrtWorld.size(); ++i) {
      wrenchContactEwrtWorld(i) = 100.0 * normal(generator);
    }
    if (contact < numPointContacts) wrenchContactEwrtWorld.tail<3>().setZero();
  }
  return sample;
}

/**
 * The generalized acceleration of `model` at the state of `sample` under the
 * joint torques `jointTorques` with the base free and the contact wrenches
 * `wrenchLinksEwrtLink` acting: Pinocchio's ABA of S^T tau + J^T W, with J^T W
 * the difference of RNEA without and with the wrenches as external forces.
 * Needs no kinematics in `data`, which it overwrites.
 */
vector_t computeFreeBaseGeneralizedAcceleration(
    const pinocchio::Model& model,
    pinocchio::Data& data,
    const Sample& sample,
    const ForceVector& wrenchLinksEwrtLink,
    const vector_t& jointTorques) {
  const vector_t zeroQdd = vector_t::Zero(model.nv);
  const vector_t nonlinearEffects =
      pinocchio::rnea(model, data, sample.q, sample.v, zeroQdd);
  const vector_t nonlinearEffectsLessContact = pinocchio::rnea(
      model, data, sample.q, sample.v, zeroQdd, wrenchLinksEwrtLink);
  vector_t generalizedTorque = nonlinearEffects - nonlinearEffectsLessContact;
  generalizedTorque.tail(jointTorques.size()) += jointTorques;
  return pinocchio::aba(model, data, sample.q, sample.v, generalizedTorque);
}

/** Expects the joint rows of the generalized acceleration `a` to be
 * `qddJoints`, relative to the larger of 1 and the largest of them. */
void expectJointAccelerations(const vector_t& a,
                              const vector_t& qddJoints,
                              int trial) {
  EXPECT_LT((a.tail(qddJoints.size()) - qddJoints).cwiseAbs().maxCoeff(),
            1.0e-6 * (1.0 + qddJoints.cwiseAbs().maxCoeff()))
      << "trial " << trial
      << ": the free-base torques do not produce the joint accelerations";
}

class RealtimeRigidBodyDynamicsTest
    : public ::testing::TestWithParam<MpcPackage> {
 protected:
  void SetUp() override {
    const std::string taskFile =
        robot::resolveResourcePath(GetParam().taskFile).value();
    const std::string urdfFile =
        robot::resolveResourcePath(GetParam().urdfFile).value();
    const ModelSettings modelSettings =
        ModelSettings::Create(taskFile, urdfFile, "realtime_dynamics_",
                              /*verbose=*/false)
            .value();
    pinocchioInterface_ = std::make_unique<PinocchioInterface>(
        loadCustomPinocchioInterface(taskFile, urdfFile, modelSettings)
            .value());
    const pinocchio::Model& model = pinocchioInterface_->getModel();
    frames_.assign(modelSettings.contactNames.size(), /*value=*/0);
    for (size_t i = 0; i < frames_.size(); ++i) {
      frames_[i] = model.getFrameId(modelSettings.contactNames[i]);
    }
    absl::StatusOr<std::unique_ptr<RealtimeRigidBodyDynamics>> dynamics =
        RealtimeRigidBodyDynamics::Create(model, frames_);
    ASSERT_TRUE(dynamics.ok()) << dynamics.status();
    dynamics_ = *std::move(dynamics);
  }

  std::unique_ptr<PinocchioInterface> pinocchioInterface_;
  ContactArray<pinocchio::FrameIndex> frames_;
  std::unique_ptr<RealtimeRigidBodyDynamics> dynamics_;
};

}  // namespace

TEST_P(RealtimeRigidBodyDynamicsTest,
       RefusesAModelWhoseRootIsNotTheMpcModelsComposite) {
  // The twin's own model has a FreeFlyer root.
  const absl::StatusOr<std::unique_ptr<RealtimeRigidBodyDynamics>> ofTwin =
      RealtimeRigidBodyDynamics::Create(dynamics_->getModel(), frames_);
  EXPECT_EQ(ofTwin.status().code(), absl::StatusCode::kInvalidArgument)
      << ofTwin.status();
  ContactArray<pinocchio::FrameIndex> missing = frames_;
  missing[1] = pinocchioInterface_->getModel().frames.size();
  EXPECT_EQ(RealtimeRigidBodyDynamics::Create(pinocchioInterface_->getModel(),
                                              missing)
                .status()
                .code(),
            absl::StatusCode::kNotFound);
}

TEST_P(RealtimeRigidBodyDynamicsTest,
       TheTwinPlacesEveryFrameWhereTheMpcModelDoes) {
  const pinocchio::Model& model = pinocchioInterface_->getModel();
  const pinocchio::Model& twin = dynamics_->getModel();
  ASSERT_EQ(twin.nq, model.nq);
  ASSERT_EQ(twin.nv, model.nv);
  ASSERT_EQ(twin.nframes, model.nframes);
  pinocchio::Data modelData(model);
  pinocchio::Data twinData(twin);
  std::mt19937 generator(/*sd=*/43);
  for (int trial = 0; trial < 20; ++trial) {
    const Sample sample = randomSample(model, generator);
    pinocchio::framesForwardKinematics(model, modelData, sample.q);
    pinocchio::framesForwardKinematics(twin, twinData, sample.q);
    for (pinocchio::FrameIndex frame = 0; frame < model.frames.size();
         ++frame) {
      ASSERT_EQ(twin.frames[frame].name, model.frames[frame].name);
      EXPECT_TRUE(twinData.oMf[frame].isApprox(modelData.oMf[frame], 1.0e-12))
          << model.frames[frame].name;
    }
    const ContactArray<matrix3_t>& rotmatContactsRtWorld =
        dynamics_->computeRotmatContactsRtWorld(sample.q);
    ASSERT_EQ(rotmatContactsRtWorld.size(), frames_.size());
    for (size_t i = 0; i < frames_.size(); ++i) {
      EXPECT_LT(
          (rotmatContactsRtWorld[i] - modelData.oMf[frames_[i]].rotation())
              .cwiseAbs()
              .maxCoeff(),
          1.0e-12)
          << "contact " << i;
    }
  }
}

TEST_P(RealtimeRigidBodyDynamicsTest, TheGravityAndTheMomentumAreTheMpcModels) {
  PinocchioInterface& mpc = *pinocchioInterface_;
  const pinocchio::Model& model = mpc.getModel();
  std::mt19937 generator(/*sd=*/47);
  for (int trial = 0; trial < 20; ++trial) {
    const Sample sample = randomSample(model, generator);
    const Eigen::Index numJoints = model.nv - 6;
    pinocchio::nonLinearEffects(model, mpc.getData(), sample.q,
                                vector_t::Zero(model.nv));
    const vector_t gravityJointTorques = mpc.getData().nle.tail(numJoints);
    EXPECT_LT((dynamics_->gravityJointTorques(sample.q) - gravityJointTorques)
                  .cwiseAbs()
                  .maxCoeff(),
              1.0e-9 * (1.0 + gravityJointTorques.cwiseAbs().maxCoeff()));

    pinocchio::computeCentroidalMap(model, mpc.getData(), sample.q);
    const vector6_t cmomComRtWorldEwrtWorld = mpc.getData().Ag * sample.v;
    EXPECT_LT((dynamics_->computeCmomComRtWorldEwrtWorld(sample.q, sample.v) -
               cmomComRtWorldEwrtWorld)
                  .cwiseAbs()
                  .maxCoeff(),
              1.0e-10 * (1.0 + cmomComRtWorldEwrtWorld.cwiseAbs().maxCoeff()));
  }
}

TEST_P(RealtimeRigidBodyDynamicsTest,
       TheFreeBaseTorquesNeedNoBaseWrenchAndAreComputeJointTorques) {
  PinocchioInterface& mpc = *pinocchioInterface_;
  const pinocchio::Model& model = mpc.getModel();
  pinocchio::Data reference(model);
  std::mt19937 generator(/*sd=*/31);
  for (int trial = 0; trial < 50; ++trial) {
    const Sample sample = randomSample(model, generator);
    const vector_t jointTorques = dynamics_->freeBaseJointTorques(
        sample.q, sample.v, sample.qddJoints, sample.wrenchContactsEwrtWorld);

    pinocchio::forwardKinematics(model, reference, sample.q);
    pinocchio::updateFramePlacements(model, reference);
    const ForceVector wrenchLinksEwrtLink = computeWrenchLinksEwrtLink(
        model, reference, frames_, sample.wrenchContactsEwrtWorld);
    const vector_t a = computeFreeBaseGeneralizedAcceleration(
        model, reference, sample, wrenchLinksEwrtLink, jointTorques);
    expectJointAccelerations(a, sample.qddJoints, trial);
    const vector_t rnea = pinocchio::rnea(model, reference, sample.q, sample.v,
                                          a, wrenchLinksEwrtLink);
    const scalar_t scale = 1.0 + rnea.cwiseAbs().maxCoeff();
    EXPECT_LT(rnea.head<6>().cwiseAbs().maxCoeff(), 1.0e-9 * scale)
        << "trial " << trial << ": the base needs a wrench";
    EXPECT_LT((rnea.tail(sample.qddJoints.size()) - jointTorques)
                  .cwiseAbs()
                  .maxCoeff(),
              1.0e-9 * scale)
        << "trial " << trial;

    const vector_t helper = computeJointTorques<scalar_t>(
        sample.q, sample.v, sample.qddJoints, sample.wrenchContactsEwrtWorld,
        frames_, mpc);
    EXPECT_LT((helper - jointTorques).cwiseAbs().maxCoeff(), 1.0e-9 * scale)
        << "trial " << trial;
  }
}

TEST_P(RealtimeRigidBodyDynamicsTest,
       TheHeldBaseTorquesAreRneaAtZeroBaseAcceleration) {
  PinocchioInterface& mpc = *pinocchioInterface_;
  const pinocchio::Model& model = mpc.getModel();
  pinocchio::Data reference(model);
  std::mt19937 generator(/*sd=*/53);
  for (int trial = 0; trial < 50; ++trial) {
    const Sample sample = randomSample(model, generator);
    const vector_t jointTorques = dynamics_->heldBaseJointTorques(
        sample.q, sample.v, sample.qddJoints, sample.wrenchContactsEwrtWorld);
    vector_t a = vector_t::Zero(model.nv);
    a.tail(sample.qddJoints.size()) = sample.qddJoints;

    pinocchio::forwardKinematics(model, reference, sample.q);
    pinocchio::updateFramePlacements(model, reference);
    const ForceVector wrenchLinksEwrtLink = computeWrenchLinksEwrtLink(
        model, reference, frames_, sample.wrenchContactsEwrtWorld);
    const vector_t rnea = pinocchio::rnea(model, reference, sample.q, sample.v,
                                          a, wrenchLinksEwrtLink);
    const scalar_t scale = 1.0 + rnea.cwiseAbs().maxCoeff();
    EXPECT_LT((rnea.tail(sample.qddJoints.size()) - jointTorques)
                  .cwiseAbs()
                  .maxCoeff(),
              1.0e-9 * scale)
        << "trial " << trial;

    const vector_t helper = computeBaseHeldJointTorques<scalar_t>(
        sample.q, sample.v, sample.qddJoints, sample.wrenchContactsEwrtWorld,
        frames_, mpc);
    EXPECT_LT((helper - jointTorques).cwiseAbs().maxCoeff(), 1.0e-9 * scale)
        << "trial " << trial;
  }
}

TEST_P(RealtimeRigidBodyDynamicsTest, NoFunctionAllocates) {
  std::mt19937 generator(/*sd=*/59);
  const Sample sample =
      randomSample(pinocchioInterface_->getModel(), generator);
  for (int pass = 0; pass < 2;
       ++pass) {  // the first pass sizes what sizes itself on first use
    const size_t before = robot::realtime::heapAllocationCountOnThisThread();
    dynamics_->gravityJointTorques(sample.q);
    dynamics_->freeBaseJointTorques(sample.q, sample.v, sample.qddJoints,
                                    sample.wrenchContactsEwrtWorld);
    dynamics_->heldBaseJointTorques(sample.q, sample.v, sample.qddJoints,
                                    sample.wrenchContactsEwrtWorld);
    dynamics_->computeCmomComRtWorldEwrtWorld(sample.q, sample.v);
    dynamics_->computeRotmatContactsRtWorld(sample.q);
    const size_t allocations =
        robot::realtime::heapAllocationCountOnThisThread() - before;
    if (pass == 1) EXPECT_EQ(allocations, 0u);
  }

  // Positive control: the same passes on the MPC model's composite root do
  // allocate, which is why the twin exists.
  PinocchioInterface& mpc = *pinocchioInterface_;
  const pinocchio::Model& model = mpc.getModel();
  pinocchio::crba(model, mpc.getData(), sample.q);
  const size_t before = robot::realtime::heapAllocationCountOnThisThread();
  pinocchio::crba(model, mpc.getData(), sample.q);
  pinocchio::nonLinearEffects(model, mpc.getData(), sample.q, sample.v);
  pinocchio::computeCentroidalMap(model, mpc.getData(), sample.q);
  const size_t compositeAllocations =
      robot::realtime::heapAllocationCountOnThisThread() - before;
  RecordProperty("pinocchio_allocations_on_the_composite_root",
                 static_cast<int>(compositeAllocations));
  EXPECT_GT(compositeAllocations, 0u);
}

// A contact set of four contacts, two point contacts at two frames of the
// model ahead of the two soles (contact order: 3-DoF first): every contact's
// wrench enters the free-base and the held-base torques, which match RNEA with
// all four as external forces, and computeJointTorques() of the same set.
TEST_P(RealtimeRigidBodyDynamicsTest, CoversEveryContactOfAFourContactSet) {
  PinocchioInterface& mpc = *pinocchioInterface_;
  const pinocchio::Model& model = mpc.getModel();
  constexpr size_t kNumContacts4 = 4;
  constexpr size_t kNumPointContacts = 2;
  ContactArray<pinocchio::FrameIndex> frames(kNumContacts4, /*value=*/0);
  // Two frames on the legs, away from the soles: the joint frames of the
  // parents of the soles' parent joints.
  for (size_t i = 0; i < kNumPointContacts; ++i) {
    const pinocchio::JointIndex soleJoint =
        model.frames[frames_[i]].parentJoint;
    frames[i] = model.getFrameId(model.names[model.parents[soleJoint]]);
  }
  frames[2] = frames_[0];
  frames[3] = frames_[1];
  for (size_t i = 0; i < kNumPointContacts; ++i) {
    ASSERT_LT(frames[i], model.frames.size()) << "contact " << i;
  }
  absl::StatusOr<std::unique_ptr<RealtimeRigidBodyDynamics>> created =
      RealtimeRigidBodyDynamics::Create(model, frames);
  ASSERT_TRUE(created.ok()) << created.status();
  RealtimeRigidBodyDynamics& dynamics = **created;

  pinocchio::Data reference(model);
  std::mt19937 generator(/*sd=*/61);
  for (int trial = 0; trial < 20; ++trial) {
    const Sample sample =
        randomSample(model, generator, kNumContacts4, kNumPointContacts);
    pinocchio::forwardKinematics(model, reference, sample.q);
    pinocchio::updateFramePlacements(model, reference);
    const ForceVector wrenchLinksEwrtLink = computeWrenchLinksEwrtLink(
        model, reference, frames, sample.wrenchContactsEwrtWorld);
    const ContactArray<matrix3_t>& rotmatContactsRtWorld =
        dynamics.computeRotmatContactsRtWorld(sample.q);
    ASSERT_EQ(rotmatContactsRtWorld.size(), kNumContacts4);
    for (size_t i = 0; i < kNumContacts4; ++i) {
      EXPECT_TRUE(rotmatContactsRtWorld[i].isApprox(
          reference.oMf[frames[i]].rotation(), 1.0e-12))
          << "contact " << i;
    }

    const vector_t freeBase = dynamics.freeBaseJointTorques(
        sample.q, sample.v, sample.qddJoints, sample.wrenchContactsEwrtWorld);
    const vector_t a = computeFreeBaseGeneralizedAcceleration(
        model, reference, sample, wrenchLinksEwrtLink, freeBase);
    expectJointAccelerations(a, sample.qddJoints, trial);
    const vector_t rnea = pinocchio::rnea(model, reference, sample.q, sample.v,
                                          a, wrenchLinksEwrtLink);
    const scalar_t scale = 1.0 + rnea.cwiseAbs().maxCoeff();
    EXPECT_LT(rnea.head<6>().cwiseAbs().maxCoeff(), 1.0e-9 * scale)
        << "trial " << trial;
    EXPECT_LT(
        (rnea.tail(sample.qddJoints.size()) - freeBase).cwiseAbs().maxCoeff(),
        1.0e-9 * scale)
        << "trial " << trial;
    const vector_t helper = computeJointTorques<scalar_t>(
        sample.q, sample.v, sample.qddJoints, sample.wrenchContactsEwrtWorld,
        frames, mpc);
    EXPECT_LT((helper - freeBase).cwiseAbs().maxCoeff(), 1.0e-9 * scale)
        << "trial " << trial;

    const vector_t heldBase = dynamics.heldBaseJointTorques(
        sample.q, sample.v, sample.qddJoints, sample.wrenchContactsEwrtWorld);
    vector_t aHeld = vector_t::Zero(model.nv);
    aHeld.tail(sample.qddJoints.size()) = sample.qddJoints;
    const vector_t rneaHeld = pinocchio::rnea(
        model, reference, sample.q, sample.v, aHeld, wrenchLinksEwrtLink);
    const scalar_t scaleHeld = 1.0 + rneaHeld.cwiseAbs().maxCoeff();
    EXPECT_LT((rneaHeld.tail(sample.qddJoints.size()) - heldBase)
                  .cwiseAbs()
                  .maxCoeff(),
              1.0e-9 * scaleHeld)
        << "trial " << trial;
  }

  // The four-contact set allocates nothing either.
  const Sample sample =
      randomSample(model, generator, kNumContacts4, kNumPointContacts);
  for (int pass = 0; pass < 2; ++pass) {
    const size_t before = robot::realtime::heapAllocationCountOnThisThread();
    dynamics.freeBaseJointTorques(sample.q, sample.v, sample.qddJoints,
                                  sample.wrenchContactsEwrtWorld);
    dynamics.heldBaseJointTorques(sample.q, sample.v, sample.qddJoints,
                                  sample.wrenchContactsEwrtWorld);
    dynamics.computeRotmatContactsRtWorld(sample.q);
    const size_t allocations =
        robot::realtime::heapAllocationCountOnThisThread() - before;
    if (pass == 1) EXPECT_EQ(allocations, 0u);
  }
}

INSTANTIATE_TEST_SUITE_P(G1,
                         RealtimeRigidBodyDynamicsTest,
                         ::testing::ValuesIn(kPackages));

}  // namespace ocs2::legged
