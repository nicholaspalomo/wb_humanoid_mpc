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

// Pinocchio forward declarations must be included first.
#include "pinocchio/fwd.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "gtest/gtest.h"
#include "ocs2_core/Types.h"
#include "ocs2_mpc/CommandData.h"
#include "ocs2_oc/oc_data/PrimalSolution.h"
#include "ocs2_pinocchio_interface/PinocchioInterface.h"
#include "pinocchio/algorithm/center-of-mass.hpp"
#include "pinocchio/algorithm/frames.hpp"
#include "pinocchio/algorithm/kinematics.hpp"
#include "pinocchio/multibody.hpp"
#include "pinocchio/multibody/fwd.hpp"
#include "pinocchio/spatial/fwd.hpp"

#include "legged_common_mpc/common/BipedFeet.h"
#include "legged_common_mpc/common/ModelSettings.h"
#include "legged_common_mpc/common/Types.h"
#include "legged_common_mpc/config/costs/CollisionConstraintFromConfig.h"
#include "legged_common_mpc/config/costs/ContactsFromConfig.h"
#include "legged_common_mpc/constraint/FootCollisionConstraint.h"
#include "legged_common_mpc/contact/ContactRectangle.h"
#include "legged_common_mpc/gait/BipedModes.h"
#include "legged_common_mpc/pinocchio_model/createPinocchioModel.h"
#include "legged_common_mpc_app/visualization/PolicySnapshot.h"
#include "legged_common_mpc_app/visualization/SceneBuilder.h"
#include "legged_common_mpc_app/visualization/SceneContract.h"
#include "legged_common_mpc_app/visualization/VisualizationConfig.h"
#include "legged_common_mpc_app/visualization/VisualizationModel.h"
#include "legged_mpc_msgs/arrows.pb.h"
#include "legged_mpc_msgs/line_strips.pb.h"
#include "legged_mpc_msgs/quaternion.pb.h"
#include "legged_mpc_msgs/robot_model_instance.pb.h"
#include "legged_mpc_msgs/robot_state_sample.nproto.h"
#include "legged_mpc_msgs/robot_state_sample.nproto.pb.h"
#include "legged_mpc_msgs/robot_state_sample.pb.h"
#include "legged_mpc_msgs/spheres.pb.h"
#include "legged_mpc_msgs/vector3.pb.h"
#include "legged_mpc_msgs/visualization_scene.pb.h"
#include "legged_nmpc/legged_common_mpc_app/visualization/test/VisualizationTestRobot.h"

namespace ocs2::legged::visualization {
namespace {

using Model = PinocchioInterface::Model;
using Data = PinocchioInterface::Data;

constexpr scalar_t kTolerance = 1.0e-9;
constexpr size_t kNodes = 21;
constexpr scalar_t kForceFootEwrtWorldZ = 300.0;
/** [m] Less than the CoM height above the feet of every robot the tests load.
 */
constexpr scalar_t kMinPosComRtContactEwrtWorldZ = 0.3;

vector3_t toVector(const legged_mpc_msgs::Vector3& vector) {
  return vector3_t(vector.x(), vector.y(), vector.z());
}

matrix3_t rotmatOf(const legged_mpc_msgs::Quaternion& msgQuatLocalRtWorld) {
  return quaternion_t(
             vector4_t(msgQuatLocalRtWorld.x(), msgQuatLocalRtWorld.y(),
                       msgQuatLocalRtWorld.z(), msgQuatLocalRtWorld.w()))
      .normalized()
      .toRotationMatrix();
}

const legged_mpc_msgs::RobotModelInstance* absl_nullable findInstance(
    const legged_mpc_msgs::VisualizationScene& scene, absl::string_view name) {
  for (const legged_mpc_msgs::RobotModelInstance& instance : scene.robots()) {
    if (instance.name() == name) {
      return &instance;
    }
  }
  return nullptr;
}

/** Expects every marker path of the scene once, and no other path: a marker
 * group is drawn, possibly empty, whatever the inputs. */
void expectEveryMarkerPathOnce(
    const legged_mpc_msgs::VisualizationScene& scene) {
  absl::flat_hash_map<std::string, int> paths;
  for (const legged_mpc_msgs::Arrows& arrows : scene.arrows()) {
    ++paths[arrows.path()];
  }
  for (const legged_mpc_msgs::Spheres& spheres : scene.spheres()) {
    ++paths[spheres.path()];
  }
  for (const legged_mpc_msgs::LineStrips& strips : scene.line_strips()) {
    ++paths[strips.path()];
  }
  const std::vector<absl::string_view> expected = {scene::kContactForceMarkers,
                                                   scene::kCenterOfPressure,
                                                   scene::kCornerForceMarkers,
                                                   scene::kPlanEndEffectors,
                                                   scene::kPlanBase,
                                                   scene::kPlanCom,
                                                   scene::kPlanFootholds,
                                                   scene::kCollisionSpheres};
  EXPECT_EQ(paths.size(), expected.size());
  for (const absl::string_view path : expected) {
    EXPECT_EQ(paths[std::string(path)], 1) << path;
  }
}

const legged_mpc_msgs::Arrows& arrowsAt(
    const legged_mpc_msgs::VisualizationScene& scene, absl::string_view path) {
  for (const legged_mpc_msgs::Arrows& arrows : scene.arrows()) {
    if (arrows.path() == path) {
      return arrows;
    }
  }
  ADD_FAILURE() << "no arrows at " << path;
  return legged_mpc_msgs::Arrows::default_instance();
}

const legged_mpc_msgs::Spheres& spheresAt(
    const legged_mpc_msgs::VisualizationScene& scene, absl::string_view path) {
  for (const legged_mpc_msgs::Spheres& spheres : scene.spheres()) {
    if (spheres.path() == path) {
      return spheres;
    }
  }
  ADD_FAILURE() << "no spheres at " << path;
  return legged_mpc_msgs::Spheres::default_instance();
}

const legged_mpc_msgs::LineStrips& lineStripsAt(
    const legged_mpc_msgs::VisualizationScene& scene, absl::string_view path) {
  for (const legged_mpc_msgs::LineStrips& strips : scene.line_strips()) {
    if (strips.path() == path) {
      return strips;
    }
  }
  ADD_FAILURE() << "no line strips at " << path;
  return legged_mpc_msgs::LineStrips::default_instance();
}

/** Forward kinematics and frame placements of `interface` at `q`. */
void forwardKinematics(PinocchioInterface& interface, const vector_t& q) {
  pinocchio::forwardKinematics(interface.getModel(), interface.getData(), q);
  pinocchio::updateFramePlacements(interface.getModel(), interface.getData());
}

/** Every link pose of `instance` equals the frame of the same name in
 * `interface`'s data. */
void expectPoseLinksRtWorld(const legged_mpc_msgs::RobotModelInstance& instance,
                            const PinocchioInterface& interface) {
  ASSERT_EQ(instance.link_names_size(), instance.pose_links_rt_world_size());
  ASSERT_GT(instance.link_names_size(), 0);
  for (int link = 0; link < instance.link_names_size(); ++link) {
    const std::string& name = instance.link_names(link);
    ASSERT_TRUE(interface.getModel().existFrame(name)) << name;
    const pinocchio::SE3& expected =
        interface.getData().oMf[interface.getModel().getFrameId(name)];
    // NOLINTBEGIN(frame-naming): the components of a Pose message, whose frames its field names
    EXPECT_LT((toVector(instance.pose_links_rt_world(link).position()) -
               expected.translation())
                  .norm(),
              kTolerance)
        << instance.name() << " " << name;
    EXPECT_TRUE(rotmatOf(instance.pose_links_rt_world(link).orientation())
                    .isApprox(expected.rotation(), 1.0e-9))
        << instance.name() << " " << name;
    // NOLINTEND(frame-naming)
  }
}

std::string formulationName(
    const ::testing::TestParamInfo<test::Formulation>& info) {
  switch (info.param) {
    case test::Formulation::kCentroidal:
      return "G1Centroidal";
    case test::Formulation::kCentroidalBasisVectors:
      return "AtlasBasisVectors";
    case test::Formulation::kWholeBody:
      return "G1WholeBody";
  }
  return "Unknown";
}

test::RobotFiles filesOf(test::Formulation formulation) {
  switch (formulation) {
    case test::Formulation::kCentroidal:
      return test::g1CentroidalFiles();
    case test::Formulation::kCentroidalBasisVectors:
      return test::atlasFiles();
    case test::Formulation::kWholeBody:
      return test::g1WholeBodyFiles();
  }
  return test::g1CentroidalFiles();
}

class SceneBuilderTest : public ::testing::TestWithParam<test::Formulation> {
 protected:
  void SetUp() override {
    robot_ = test::TestRobot::load(filesOf(GetParam()), GetParam());
    const absl::StatusOr<VisualizationConfig> config =
        loadVisualizationConfig(robot_->taskFile(), robot_->modelSettings());
    ASSERT_TRUE(config.ok()) << config.status();
    config_ = *config;
    absl::StatusOr<std::unique_ptr<SceneBuilder>> builder =
        SceneBuilder::Create(robot_->model(), config_);
    ASSERT_TRUE(builder.ok()) << builder.status();
    builder_ = std::move(*builder);

    observation_ = robot_->observation(/*time=*/0.0, kBipedModeStance);
    makePolicy(kForceFootEwrtWorldZ);
    const legged_mpc_msgs::RobotStateSample proto = robot_->robotState(
        /*time=*/0.02, vector3_t(0.1, -0.2, 0.75), vector3_t(0.05, -0.1, 0.4));
    ASSERT_TRUE(msgs::FromProto(proto, &sample_).ok());
  }

  void makePolicy(scalar_t forceFootEwrtWorldZ) {
    CommandData command;
    PrimalSolution solution;
    robot_->makePolicy(/*startTime=*/0.0, kNodes, forceFootEwrtWorldZ,
                       vector2_t(0.02, -0.01), &command, &solution);
    // The reference at the plan's end is the nominal state, not the plan's last
    // state.
    command.mpcTargetTrajectories_.stateTrajectory.back() =
        robot_->nominalState();
    policy_.assign(command, solution);
  }

  legged_mpc_msgs::VisualizationScene build(const SceneInputs& inputs) {
    legged_mpc_msgs::VisualizationScene scene;
    const absl::Status status = builder_->build(inputs, &scene);
    EXPECT_TRUE(status.ok()) << status;
    return scene;
  }

  SceneInputs allInputs() const {
    SceneInputs inputs;
    inputs.observation = &observation_;
    inputs.policy = &policy_;
    inputs.policyVersion = 1;
    inputs.robotState = &sample_;
    return inputs;
  }

  /** The MPC model's input of the policy at the observation, as the scene
   * evaluates it. */
  vector_t inputAtObservation() const {
    vector_t state;
    vector_t input;
    samplePlan(policy_, robot_->stateManifold(), observation_.time, &state,
               &input);
    return input;
  }

  std::unique_ptr<test::TestRobot> robot_;
  VisualizationConfig config_;
  std::unique_ptr<SceneBuilder> builder_;
  SystemObservation observation_;
  PolicySnapshot policy_;
  msgs::RobotStateSample sample_;
};

TEST_P(SceneBuilderTest, EveryMarkerPathIsInTheSceneOnceAndTheThreeRobotsAre) {
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  EXPECT_EQ(scene.time(), sample_.time);
  expectEveryMarkerPathOnce(scene);
  ASSERT_EQ(scene.robots_size(), 3);
  EXPECT_NE(findInstance(scene, scene::kMeasuredInstance), nullptr);
  EXPECT_NE(findInstance(scene, scene::kTerminalStateInstance), nullptr);
  EXPECT_NE(findInstance(scene, scene::kTerminalTargetInstance), nullptr);
}

TEST_P(SceneBuilderTest, TheMeasuredRobotHasEveryJointOfTheUrdf) {
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  const legged_mpc_msgs::RobotModelInstance* absl_nullable measured =
      findInstance(scene, scene::kMeasuredInstance);
  ASSERT_NE(measured, nullptr);

  // An independent model of the full URDF with the MPC's
  // Composite(Translation, Spherical) root, its quaternion (x, y, z, w) built
  // from the sample's roll, pitch and yaw, every joint set by name from the
  // sample.
  PinocchioInterface reference =
      createDefaultPinocchioInterface(robot_->urdfFile());
  const Model& model = reference.getModel();
  vector_t q = vector_t::Zero(model.nq);
  ASSERT_EQ(model.nq, model.nv + 1);
  q.head<3>() = vector3_t(sample_.pos_base_rt_world_ewrt_world.x,
                          sample_.pos_base_rt_world_ewrt_world.y,
                          sample_.pos_base_rt_world_ewrt_world.z);
  q.segment<4>(3) =
      test::unitQuaternionOfRollPitchYaw(vector3_t(0.05, -0.1, 0.4)).coeffs();
  absl::flat_hash_map<std::string, scalar_t> jointPositions;
  for (size_t joint = 0; joint < sample_.joint_names.size(); ++joint) {
    jointPositions[sample_.joint_names[joint]] =
        sample_.joint_positions[static_cast<Eigen::Index>(joint)];
  }
  size_t jointsSet = 0;
  for (pinocchio::JointIndex joint = 2;
       joint < static_cast<pinocchio::JointIndex>(model.njoints); ++joint) {
    const absl::flat_hash_map<std::string, scalar_t>::const_iterator found =
        jointPositions.find(model.names[joint]);
    if (found != jointPositions.end()) {
      ASSERT_EQ(model.joints[joint].nq(), 1);
      q[model.joints[joint].idx_q()] = found->second;
      ++jointsSet;
    }
  }
  EXPECT_EQ(jointsSet, robot_->modelSettings().fullJointNames.size());
  forwardKinematics(reference, q);
  expectPoseLinksRtWorld(*measured, reference);

  size_t links = 0;
  for (const pinocchio::Frame& frame : model.frames) {
    links += frame.type == pinocchio::BODY && frame.name != "universe" ? 1 : 0;
  }
  EXPECT_EQ(static_cast<size_t>(measured->link_names_size()), links);
}

TEST_P(SceneBuilderTest,
       TheTerminalRobotsAreThePlansLastNodeAndTheReferenceThere) {
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  PinocchioInterface reference = robot_->makeReferencePinocchioInterface();
  forwardKinematics(reference, robot_->robotModel().getGeneralizedCoordinates(
                                   policy_.state.back()));
  const legged_mpc_msgs::RobotModelInstance* absl_nullable terminalState =
      findInstance(scene, scene::kTerminalStateInstance);
  ASSERT_NE(terminalState, nullptr);
  expectPoseLinksRtWorld(*terminalState, reference);

  forwardKinematics(reference, robot_->robotModel().getGeneralizedCoordinates(
                                   robot_->nominalState()));
  const legged_mpc_msgs::RobotModelInstance* absl_nullable terminalTarget =
      findInstance(scene, scene::kTerminalTargetInstance);
  ASSERT_NE(terminalTarget, nullptr);
  expectPoseLinksRtWorld(*terminalTarget, reference);
  EXPECT_EQ(terminalTarget->link_names_size(),
            terminalState->link_names_size());
}

TEST_P(SceneBuilderTest, ContactForcesEndAtTheCentersOfPressure) {
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  const legged_mpc_msgs::Arrows& contactArrows =
      arrowsAt(scene, scene::kContactForceMarkers);
  ASSERT_EQ(contactArrows.pos_arrowheads_rt_arrow_ewrt_world_size(),
            static_cast<int>(robot_->modelSettings().numContacts()));
  ASSERT_EQ(contactArrows.pos_arrows_rt_world_ewrt_world_size(),
            static_cast<int>(robot_->modelSettings().numContacts()));

  PinocchioInterface reference = robot_->makeReferencePinocchioInterface();
  forwardKinematics(reference, robot_->robotModel().getGeneralizedCoordinates(
                                   observation_.state));
  const vector_t input = inputAtObservation();
  vector3_t weightedSumPosCopRtWorldEwrtWorld = vector3_t::Zero();
  scalar_t sumForceContactsEwrtWorldZ = 0.0;
  for (size_t contact = 0; contact < robot_->modelSettings().numContacts();
       ++contact) {
    const pinocchio::SE3& frame =
        reference.getData().oMf[reference.getModel().getFrameId(
            robot_->modelSettings().contactNames[contact])];
    const vector6_t wrenchContactEwrtWorld =
        robot_->robotModel().getWrenchContactEwrtWorld(observation_.state,
                                                       input, contact);
    const vector3_t forceContactEwrtContact =
        frame.rotation().transpose() * wrenchContactEwrtWorld.head<3>();
    const vector3_t torqueContactEwrtContact =
        frame.rotation().transpose() * wrenchContactEwrtWorld.tail<3>();
    const vector3_t posCopRtWorldEwrtWorld = frame.act(vector3_t(
        -torqueContactEwrtContact.y() / forceContactEwrtContact.z(),
        torqueContactEwrtContact.x() / forceContactEwrtContact.z(), 0.0));
    const vector3_t posArrowheadRtArrowEwrtWorld =
        toVector(contactArrows.pos_arrowheads_rt_arrow_ewrt_world(
            static_cast<int>(contact)));
    const vector3_t posArrowheadRtWorldEwrtWorld =
        toVector(contactArrows.pos_arrows_rt_world_ewrt_world(
            static_cast<int>(contact))) +
        posArrowheadRtArrowEwrtWorld;
    EXPECT_TRUE((posArrowheadRtWorldEwrtWorld - posCopRtWorldEwrtWorld).norm() <
                1.0e-9)
        << "contact " << contact << ": "
        << posArrowheadRtWorldEwrtWorld.transpose() << " vs "
        << posCopRtWorldEwrtWorld.transpose();
    EXPECT_TRUE(
        (posArrowheadRtArrowEwrtWorld -
         wrenchContactEwrtWorld.head<3>() / scene::kNewtonsPerArrowMeter)
            .norm() < 1.0e-9)
        << contact;
    weightedSumPosCopRtWorldEwrtWorld +=
        wrenchContactEwrtWorld.z() * posCopRtWorldEwrtWorld;
    sumForceContactsEwrtWorldZ += wrenchContactEwrtWorld.z();
    if (GetParam() != test::Formulation::kCentroidalBasisVectors) {
      // The world wrench the policy was written with: 300 N up, 15 N forward.
      EXPECT_NEAR(posArrowheadRtArrowEwrtWorld.z(),
                  kForceFootEwrtWorldZ / scene::kNewtonsPerArrowMeter, 1.0e-9);
      EXPECT_NEAR(posArrowheadRtArrowEwrtWorld.x(),
                  0.05 * kForceFootEwrtWorldZ / scene::kNewtonsPerArrowMeter,
                  1.0e-9);
    }
  }
  const legged_mpc_msgs::Spheres& centerOfPressure =
      spheresAt(scene, scene::kCenterOfPressure);
  ASSERT_EQ(centerOfPressure.pos_spheres_rt_world_ewrt_world_size(), 1);
  EXPECT_TRUE((toVector(centerOfPressure.pos_spheres_rt_world_ewrt_world(0)) -
               weightedSumPosCopRtWorldEwrtWorld / sumForceContactsEwrtWorldZ)
                  .norm() < 1.0e-9);
}

TEST_P(SceneBuilderTest, TheCornerForcesAreEquivalentToTheContactWrench) {
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  const legged_mpc_msgs::Arrows& corners =
      arrowsAt(scene, scene::kCornerForceMarkers);
  ASSERT_EQ(corners.pos_arrowheads_rt_arrow_ewrt_world_size(),
            static_cast<int>(4 * robot_->modelSettings().numContacts()));

  PinocchioInterface reference = robot_->makeReferencePinocchioInterface();
  forwardKinematics(reference, robot_->robotModel().getGeneralizedCoordinates(
                                   observation_.state));
  const vector_t input = inputAtObservation();
  for (size_t contact = 0; contact < robot_->modelSettings().numContacts();
       ++contact) {
    const Model& model = reference.getModel();
    const vector3_t posContactRtWorldEwrtWorld =
        reference.getData()
            .oMf[model.getFrameId(
                robot_->modelSettings().contactNames[contact])]
            .translation();
    const ContactRectangle rectangle =
        contactRectangleFromConfig(robot_->task().contacts,
                                   robot_->modelSettings(),
                                   static_cast<int>(contact))
            .value();
    // The corner forces' net force and net moment about the contact frame.
    vector3_t forceContactEwrtWorld = vector3_t::Zero();
    vector3_t torqueContactEwrtWorld = vector3_t::Zero();
    for (size_t corner = 0; corner < 4; ++corner) {
      const int arrow = static_cast<int>(4 * contact + corner);
      const vector3_t forceCornerEwrtWorld =
          toVector(corners.pos_arrowheads_rt_arrow_ewrt_world(arrow)) *
          scene::kNewtonsPerArrowMeter;
      const vector3_t posArrowheadRtWorldEwrtWorld =
          toVector(corners.pos_arrows_rt_world_ewrt_world(arrow)) +
          toVector(corners.pos_arrowheads_rt_arrow_ewrt_world(arrow));
      const vector3_t posCornerRtWorldEwrtWorld =
          reference.getData()
              .oMf[model.getFrameId(
                  rectangle.getPolygonPointFrameName(static_cast<int>(corner)))]
              .translation();
      EXPECT_TRUE(
          (posArrowheadRtWorldEwrtWorld - posCornerRtWorldEwrtWorld).norm() <
          1.0e-9)
          << contact << " " << corner;
      forceContactEwrtWorld += forceCornerEwrtWorld;
      torqueContactEwrtWorld +=
          (posCornerRtWorldEwrtWorld - posContactRtWorldEwrtWorld)
              .cross(forceCornerEwrtWorld);
    }
    const vector6_t wrenchContactEwrtWorld =
        robot_->robotModel().getWrenchContactEwrtWorld(observation_.state,
                                                       input, contact);
    EXPECT_TRUE(
        (forceContactEwrtWorld - wrenchContactEwrtWorld.head<3>()).norm() <
        1.0e-6)
        << forceContactEwrtWorld.transpose() << " vs "
        << wrenchContactEwrtWorld.head<3>().transpose();
    EXPECT_TRUE(
        (torqueContactEwrtWorld - wrenchContactEwrtWorld.tail<3>()).norm() <
        1.0e-6)
        << torqueContactEwrtWorld.transpose() << " vs "
        << wrenchContactEwrtWorld.tail<3>().transpose();
  }
}

TEST_P(SceneBuilderTest, ASwingFootHasNoContactMarkers) {
  observation_.mode = kBipedModeRf;
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  EXPECT_EQ(arrowsAt(scene, scene::kContactForceMarkers)
                .pos_arrowheads_rt_arrow_ewrt_world_size(),
            1);
  EXPECT_EQ(arrowsAt(scene, scene::kCornerForceMarkers)
                .pos_arrowheads_rt_arrow_ewrt_world_size(),
            4);
}

TEST_P(SceneBuilderTest, ACenterOfPressureWithoutForceIsTheContactFrameNotNan) {
  makePolicy(/*forceFootEwrtWorldZ=*/0.0);
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  PinocchioInterface reference = robot_->makeReferencePinocchioInterface();
  forwardKinematics(reference, robot_->robotModel().getGeneralizedCoordinates(
                                   observation_.state));
  const legged_mpc_msgs::Arrows& contactArrows =
      arrowsAt(scene, scene::kContactForceMarkers);
  ASSERT_EQ(contactArrows.pos_arrowheads_rt_arrow_ewrt_world_size(),
            static_cast<int>(robot_->modelSettings().numContacts()));
  for (size_t contact = 0; contact < robot_->modelSettings().numContacts();
       ++contact) {
    const vector3_t posArrowheadRtWorldEwrtWorld =
        toVector(contactArrows.pos_arrows_rt_world_ewrt_world(
            static_cast<int>(contact))) +
        toVector(contactArrows.pos_arrowheads_rt_arrow_ewrt_world(
            static_cast<int>(contact)));
    ASSERT_TRUE(posArrowheadRtWorldEwrtWorld.allFinite());
    const vector3_t posContactRtWorldEwrtWorld =
        reference.getData()
            .oMf[reference.getModel().getFrameId(
                robot_->modelSettings().contactNames[contact])]
            .translation();
    EXPECT_TRUE(
        (posArrowheadRtWorldEwrtWorld - posContactRtWorldEwrtWorld).norm() <
        1.0e-9);
  }
  EXPECT_EQ(spheresAt(scene, scene::kCenterOfPressure)
                .pos_spheres_rt_world_ewrt_world_size(),
            0);
  for (const legged_mpc_msgs::Arrows& arrows : scene.arrows()) {
    for (const legged_mpc_msgs::Vector3& vector :
         arrows.pos_arrowheads_rt_arrow_ewrt_world()) {
      EXPECT_TRUE(toVector(vector).allFinite()) << arrows.path();
    }
  }
}

TEST_P(SceneBuilderTest, TheCollisionSpheresAreAtTheirFrames) {
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  PinocchioInterface reference = robot_->makeReferencePinocchioInterface();
  forwardKinematics(reference, robot_->robotModel().getGeneralizedCoordinates(
                                   observation_.state));
  const FootCollisionConstraint::Config collision =
      footCollisionConstraintConfigFromConfig(
          robot_->task().collision_constraint)
          .value();
  std::vector<std::pair<std::string, scalar_t>> expected;
  for (const std::string* absl_nonnull frame :
       {&collision.leftAnkleFrame, &collision.rightAnkleFrame,
        &collision.leftFootCenterFrame, &collision.rightFootCenterFrame,
        &collision.leftFootFrame1, &collision.rightFootFrame1,
        &collision.leftFootFrame2, &collision.rightFootFrame2}) {
    if (!frame->empty() && reference.getModel().existFrame(*frame)) {
      expected.emplace_back(*frame, collision.footCollisionSphereRadius);
    }
  }
  for (const std::string* absl_nonnull frame :
       {&collision.leftKneeFrame, &collision.rightKneeFrame}) {
    if (!frame->empty() && reference.getModel().existFrame(*frame)) {
      expected.emplace_back(*frame, collision.kneeCollisionSphereRadius);
    }
  }
  const legged_mpc_msgs::Spheres& spheres =
      spheresAt(scene, scene::kCollisionSpheres);
  ASSERT_EQ(spheres.pos_spheres_rt_world_ewrt_world_size(),
            static_cast<int>(expected.size()));
  ASSERT_EQ(spheres.radii_size(), static_cast<int>(expected.size()));
  EXPECT_GE(expected.size(), 6u);
  for (size_t sphere = 0; sphere < expected.size(); ++sphere) {
    const vector3_t posLinkRtWorldEwrtWorld =
        reference.getData()
            .oMf[reference.getModel().getFrameId(expected[sphere].first)]
            .translation();
    EXPECT_TRUE((toVector(spheres.pos_spheres_rt_world_ewrt_world(
                     static_cast<int>(sphere))) -
                 posLinkRtWorldEwrtWorld)
                    .norm() < 1.0e-9)
        << expected[sphere].first;
    EXPECT_FLOAT_EQ(spheres.radii(static_cast<int>(sphere)),
                    static_cast<float>(expected[sphere].second));
  }
}

TEST_P(SceneBuilderTest, WithoutSphereRadiiThereAreNoCollisionSpheres) {
  // The robot's task file without the lines that set the two radii of
  // collision_constraint.
  std::ifstream stream(robot_->taskFile());
  std::string withoutRadii;
  int removed = 0;
  for (std::string line; std::getline(stream, line);) {
    if (absl::StrContains(line, "_collision_sphere_radius:") &&
        !absl::StartsWith(absl::StripLeadingAsciiWhitespace(line), "#")) {
      ++removed;
      continue;
    }
    absl::StrAppend(&withoutRadii, line, "\n");
  }
  ASSERT_EQ(removed, 2) << "the task file sets foot_collision_sphere_radius "
                           "and knee_collision_sphere_radius once each";
  const char* absl_nullable directory = std::getenv("TEST_TMPDIR");
  const std::string taskFile =
      absl::StrCat(directory != nullptr ? directory : "/tmp",
                   "/task_without_radii.textproto");
  std::ofstream(taskFile) << withoutRadii;
  VisualizationModel model = robot_->model();
  model.taskFile = taskFile;
  absl::StatusOr<std::unique_ptr<SceneBuilder>> builder =
      SceneBuilder::Create(model, config_);
  ASSERT_TRUE(builder.ok()) << builder.status();
  legged_mpc_msgs::VisualizationScene scene;
  ASSERT_TRUE((*builder)->build(allInputs(), &scene).ok());
  EXPECT_EQ(spheresAt(scene, scene::kCollisionSpheres)
                .pos_spheres_rt_world_ewrt_world_size(),
            0);
}

TEST_P(SceneBuilderTest, AUrdfThatDoesNotParseIsRefused) {
  VisualizationModel model = robot_->model();
  model.urdfFile = "/nonexistent/robot.urdf";
  const absl::StatusOr<std::unique_ptr<SceneBuilder>> builder =
      SceneBuilder::Create(model, config_);
  ASSERT_FALSE(builder.ok());
  EXPECT_EQ(builder.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_TRUE(absl::StrContains(builder.status().message(),
                                "does not give a Pinocchio model"))
      << builder.status();
  EXPECT_TRUE(absl::StrContains(builder.status().message(), model.urdfFile))
      << builder.status();
}

TEST_P(SceneBuilderTest, ATaskFileWhoseContactPolygonsDoNotLoadIsRefused) {
  VisualizationModel model = robot_->model();
  model.taskFile = "/nonexistent/task.textproto";
  const absl::StatusOr<std::unique_ptr<SceneBuilder>> builder =
      SceneBuilder::Create(model, config_);
  ASSERT_FALSE(builder.ok());
  EXPECT_EQ(builder.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_TRUE(absl::StrContains(builder.status().message(),
                                "the contact polygons do not load"))
      << builder.status();
  EXPECT_TRUE(absl::StrContains(builder.status().message(), model.taskFile))
      << builder.status();
}

TEST_P(SceneBuilderTest, ThePlanIsTheFramesBaseAndTheComAtItsHeight) {
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  PinocchioInterface reference = robot_->makeReferencePinocchioInterface();
  const Model& model = reference.getModel();

  const legged_mpc_msgs::LineStrips& endEffectors =
      lineStripsAt(scene, scene::kPlanEndEffectors);
  const legged_mpc_msgs::LineStrips& base =
      lineStripsAt(scene, scene::kPlanBase);
  const legged_mpc_msgs::LineStrips& com = lineStripsAt(scene, scene::kPlanCom);
  ASSERT_EQ(endEffectors.strips_size(),
            static_cast<int>(config_.planFrames.size()));
  ASSERT_EQ(base.strips_size(), 1);
  ASSERT_EQ(com.strips_size(), 1);
  ASSERT_EQ(base.strips(0).pos_strippoints_rt_world_ewrt_world_size(),
            static_cast<int>(kNodes));
  ASSERT_EQ(com.strips(0).pos_strippoints_rt_world_ewrt_world_size(),
            static_cast<int>(kNodes));
  // The MPC's robot instances list the links of the MPC's model.
  const legged_mpc_msgs::RobotModelInstance* absl_nullable terminalState =
      findInstance(scene, scene::kTerminalStateInstance);
  ASSERT_NE(terminalState, nullptr);
  ASSERT_GT(terminalState->link_names_size(), 0);
  const std::string& rootLink = terminalState->link_names(0);
  for (size_t node = 0; node < kNodes; ++node) {
    const vector_t q =
        robot_->robotModel().getGeneralizedCoordinates(policy_.state[node]);
    forwardKinematics(reference, q);
    const int point = static_cast<int>(node);
    for (size_t frame = 0; frame < config_.planFrames.size(); ++frame) {
      ASSERT_EQ(endEffectors.strips(static_cast<int>(frame))
                    .pos_strippoints_rt_world_ewrt_world_size(),
                static_cast<int>(kNodes));
      const vector3_t expected =
          reference.getData()
              .oMf[model.getFrameId(config_.planFrames[frame])]
              .translation();
      EXPECT_TRUE((toVector(endEffectors.strips(static_cast<int>(frame))
                                .pos_strippoints_rt_world_ewrt_world(point)) -
                   expected)
                      .norm() < 1.0e-9)
          << config_.planFrames[frame] << " node " << node;
    }
    // The base is the root link: the MPC model's first link.
    const vector3_t posBaseRtWorldEwrtWorld =
        reference.getData().oMf[model.getFrameId(rootLink)].translation();
    EXPECT_TRUE(
        (toVector(base.strips(0).pos_strippoints_rt_world_ewrt_world(point)) -
         posBaseRtWorldEwrtWorld)
            .norm() < 1.0e-9)
        << node;
    // The CoM is the whole-body CoM of the node's state, at its own height: not
    // flattened onto the ground the feet stand on, so that it stands a pendulum
    // height above every contact frame.
    const vector3_t posComRtWorldEwrtWorld = pinocchio::centerOfMass(
        model, reference.getData(), q, /*computeSubtreeComs=*/false);
    EXPECT_TRUE(
        (toVector(com.strips(0).pos_strippoints_rt_world_ewrt_world(point)) -
         posComRtWorldEwrtWorld)
            .norm() < 1.0e-9)
        << node;
    forwardKinematics(reference, q);
    for (size_t contact = 0; contact < robot_->modelSettings().numContacts();
         ++contact) {
      const scalar_t posContactRtWorldEwrtWorldZ =
          reference.getData()
              .oMf[model.getFrameId(
                  robot_->modelSettings().contactNames[contact])]
              .translation()
              .z();
      EXPECT_GT(com.strips(0).pos_strippoints_rt_world_ewrt_world(point).z() -
                    posContactRtWorldEwrtWorldZ,
                kMinPosComRtContactEwrtWorldZ)
          << node;
    }
  }
}

TEST_P(SceneBuilderTest, AFootholdIsWhereAFootLandsInTheHorizon) {
  const legged_mpc_msgs::VisualizationScene scene = build(allInputs());
  // The left foot swings from 0.3 s to 0.6 s and lands at 0.6 s; nothing else
  // lands.
  const legged_mpc_msgs::Spheres& footholds =
      spheresAt(scene, scene::kPlanFootholds);
  ASSERT_EQ(footholds.pos_spheres_rt_world_ewrt_world_size(), 1);
  ASSERT_EQ(footholds.colors_size(), 1);
  vector_t state;
  vector_t input;
  samplePlan(policy_, robot_->stateManifold(), /*time=*/0.6, &state, &input);
  PinocchioInterface reference = robot_->makeReferencePinocchioInterface();
  forwardKinematics(reference,
                    robot_->robotModel().getGeneralizedCoordinates(state));
  const vector3_t posLfootRtWorldEwrtWorld =
      reference.getData()
          .oMf[reference.getModel().getFrameId(
              robot_->modelSettings().contactNames[kContactLeftIndex])]
          .translation();
  EXPECT_TRUE((toVector(footholds.pos_spheres_rt_world_ewrt_world(0)) -
               posLfootRtWorldEwrtWorld)
                  .norm() < 1.0e-9);
  EXPECT_FLOAT_EQ(footholds.colors(0).r(), scene::kPurple.r);
  EXPECT_FLOAT_EQ(footholds.colors(0).a(), 1.0f);
}

TEST_P(SceneBuilderTest, ASampleAloneDrawsTheMeasuredRobotAndEmptyMarkers) {
  SceneInputs inputs;
  inputs.robotState = &sample_;
  const legged_mpc_msgs::VisualizationScene scene = build(inputs);
  EXPECT_EQ(scene.time(), sample_.time);
  ASSERT_EQ(scene.robots_size(), 1);
  EXPECT_EQ(scene.robots(0).name(), scene::kMeasuredInstance);
  expectEveryMarkerPathOnce(scene);
  for (const legged_mpc_msgs::Arrows& arrows : scene.arrows()) {
    EXPECT_EQ(arrows.pos_arrowheads_rt_arrow_ewrt_world_size(), 0)
        << arrows.path();
  }
  for (const legged_mpc_msgs::Spheres& spheres : scene.spheres()) {
    EXPECT_EQ(spheres.pos_spheres_rt_world_ewrt_world_size(), 0)
        << spheres.path();
  }
  for (const legged_mpc_msgs::LineStrips& strips : scene.line_strips()) {
    EXPECT_EQ(strips.strips_size(), 0) << strips.path();
  }
}

TEST_P(SceneBuilderTest, WithoutASampleTheMeasuredRobotIsTheObservation) {
  SceneInputs inputs = allInputs();
  inputs.robotState = nullptr;
  const legged_mpc_msgs::VisualizationScene scene = build(inputs);
  EXPECT_EQ(scene.time(), observation_.time);
  const legged_mpc_msgs::RobotModelInstance* absl_nullable measured =
      findInstance(scene, scene::kMeasuredInstance);
  ASSERT_NE(measured, nullptr);
  PinocchioInterface reference = robot_->makeReferencePinocchioInterface();
  forwardKinematics(reference, robot_->robotModel().getGeneralizedCoordinates(
                                   observation_.state));
  expectPoseLinksRtWorld(*measured, reference);
}

TEST_P(SceneBuilderTest, WithNothingToDrawThereIsNoScene) {
  legged_mpc_msgs::VisualizationScene scene;
  SceneInputs inputs;
  inputs.policy = &policy_;
  EXPECT_EQ(builder_->build(inputs, &scene).code(),
            absl::StatusCode::kFailedPrecondition);
  // An observation of other dimensions than the model's does not count.
  SystemObservation wrong = observation_;
  wrong.state.conservativeResize(wrong.state.size() - 1);
  inputs.observation = &wrong;
  EXPECT_EQ(builder_->build(inputs, &scene).code(),
            absl::StatusCode::kFailedPrecondition);
}

TEST_P(SceneBuilderTest, ThePlanIsComputedAgainOnlyForANewPolicy) {
  SceneInputs inputs = allInputs();
  const legged_mpc_msgs::VisualizationScene first = build(inputs);
  for (vector_t& state : policy_.state) {
    vector3_t posBaseRtWorldEwrtWorld =
        robot_->robotModel().getPosBaseRtWorldEwrtWorld(state);
    posBaseRtWorldEwrtWorld.y() += 0.5;
    robot_->robotModel().setPosBaseRtWorldEwrtWorld(state,
                                                    posBaseRtWorldEwrtWorld);
  }
  const legged_mpc_msgs::VisualizationScene same = build(inputs);
  EXPECT_EQ(lineStripsAt(same, scene::kPlanBase).SerializeAsString(),
            lineStripsAt(first, scene::kPlanBase).SerializeAsString());
  inputs.policyVersion = 2;
  const legged_mpc_msgs::VisualizationScene changed = build(inputs);
  EXPECT_NEAR(lineStripsAt(changed, scene::kPlanBase)
                      .strips(0)
                      .pos_strippoints_rt_world_ewrt_world(0)
                      .y() -
                  lineStripsAt(first, scene::kPlanBase)
                      .strips(0)
                      .pos_strippoints_rt_world_ewrt_world(0)
                      .y(),
              0.5, 1.0e-9);
  // A policy of other dimensions is no policy: no plan and no terminal robots.
  policy_.input.front().resize(1);
  inputs.policyVersion = 3;
  const legged_mpc_msgs::VisualizationScene without = build(inputs);
  EXPECT_EQ(lineStripsAt(without, scene::kPlanBase).strips_size(), 0);
  EXPECT_EQ(findInstance(without, scene::kTerminalStateInstance), nullptr);
  EXPECT_EQ(arrowsAt(without, scene::kContactForceMarkers)
                .pos_arrowheads_rt_arrow_ewrt_world_size(),
            0);
}

INSTANTIATE_TEST_SUITE_P(
    Formulations,
    SceneBuilderTest,
    ::testing::Values(test::Formulation::kCentroidal,
                      test::Formulation::kCentroidalBasisVectors,
                      test::Formulation::kWholeBody),
    formulationName);

/** Returns the lowest point of the wheel of rolling contact `contact` at the
 * frame placements of `reference`. */
vector3_t posContactRtWorldEwrtWorld(const PinocchioInterface& reference,
                                     const ModelSettings& settings,
                                     size_t contact) {
  return reference.getData()
             .oMf[reference.getModel().getFrameId(
                 settings.contactNames[contact])]
             .translation() -
         settings.wheelRadius(contact) * vector3_t::UnitZ();
}

// Tron1's rolling contacts (legged_nmpc/docs/rolling_contact/README.md):
// their frames are the wheel centers, their forces act at the wheels' lowest
// points, and the scene draws the forces, the planned paths and the footholds
// there.
TEST(SceneBuilderRollingContactTest,
     TheWheelForcesPathsAndFootholdsAreAtTheWheelsLowestPoints) {
  const std::unique_ptr<test::TestRobot> robot =
      test::TestRobot::load(test::tron1Files(), test::Formulation::kCentroidal);
  const ModelSettings& settings = robot->modelSettings();
  ASSERT_TRUE(settings.hasRollingContacts());
  const absl::StatusOr<VisualizationConfig> config =
      loadVisualizationConfig(robot->taskFile(), settings);
  ASSERT_TRUE(config.ok()) << config.status();
  ASSERT_EQ(config->planFrames, settings.contactNames)
      << "the plan frames default to the contact frames";
  absl::StatusOr<std::unique_ptr<SceneBuilder>> builder =
      SceneBuilder::Create(robot->model(), *config);
  ASSERT_TRUE(builder.ok()) << builder.status();
  const SystemObservation observation =
      robot->observation(/*time=*/0.0, kBipedModeStance);
  CommandData command;
  PrimalSolution solution;
  robot->makePolicy(/*startTime=*/0.0, kNodes, kForceFootEwrtWorldZ,
                    vector2_t::Zero(), &command, &solution);
  PolicySnapshot policy;
  policy.assign(command, solution);
  SceneInputs inputs;
  inputs.observation = &observation;
  inputs.policy = &policy;
  inputs.policyVersion = 1;
  legged_mpc_msgs::VisualizationScene scene;
  const absl::Status status = (*builder)->build(inputs, &scene);
  ASSERT_TRUE(status.ok()) << status;

  PinocchioInterface reference = robot->makeReferencePinocchioInterface();

  // The force arrows end at the contact points of the observed state.
  forwardKinematics(reference, robot->robotModel().getGeneralizedCoordinates(
                                   observation.state));
  const legged_mpc_msgs::Arrows& contactArrows =
      arrowsAt(scene, scene::kContactForceMarkers);
  ASSERT_EQ(contactArrows.pos_arrows_rt_world_ewrt_world_size(),
            static_cast<int>(settings.numContacts()));
  for (size_t contact = 0; contact < settings.numContacts(); ++contact) {
    const int index = static_cast<int>(contact);
    const vector3_t posArrowheadRtWorldEwrtWorld =
        toVector(contactArrows.pos_arrows_rt_world_ewrt_world(index)) +
        toVector(contactArrows.pos_arrowheads_rt_arrow_ewrt_world(index));
    EXPECT_LT((posArrowheadRtWorldEwrtWorld -
               posContactRtWorldEwrtWorld(reference, settings, contact))
                  .norm(),
              kTolerance)
        << settings.contactNames[contact];
  }
  EXPECT_EQ(spheresAt(scene, scene::kCenterOfPressure)
                .pos_spheres_rt_world_ewrt_world_size(),
            0)
      << "the center of pressure is of the 6-DoF contacts";

  // The planned paths of the contact frames are those of the contact points.
  const legged_mpc_msgs::LineStrips& endEffectors =
      lineStripsAt(scene, scene::kPlanEndEffectors);
  ASSERT_EQ(endEffectors.strips_size(),
            static_cast<int>(settings.numContacts()));
  for (size_t node = 0; node < kNodes; ++node) {
    forwardKinematics(reference, robot->robotModel().getGeneralizedCoordinates(
                                     policy.state[node]));
    for (size_t contact = 0; contact < settings.numContacts(); ++contact) {
      EXPECT_LT((toVector(endEffectors.strips(static_cast<int>(contact))
                              .pos_strippoints_rt_world_ewrt_world(
                                  static_cast<int>(node))) -
                 posContactRtWorldEwrtWorld(reference, settings, contact))
                    .norm(),
                kTolerance)
          << settings.contactNames[contact] << " node " << node;
    }
  }

  // The left wheel lands at 0.6 s: its foothold is its contact point then.
  const legged_mpc_msgs::Spheres& footholds =
      spheresAt(scene, scene::kPlanFootholds);
  ASSERT_EQ(footholds.pos_spheres_rt_world_ewrt_world_size(), 1);
  vector_t state;
  vector_t input;
  samplePlan(policy, robot->stateManifold(), /*time=*/0.6, &state, &input);
  forwardKinematics(reference,
                    robot->robotModel().getGeneralizedCoordinates(state));
  EXPECT_LT((toVector(footholds.pos_spheres_rt_world_ewrt_world(0)) -
             posContactRtWorldEwrtWorld(reference, settings, kContactLeftIndex))
                .norm(),
            kTolerance);
}

}  // namespace
}  // namespace ocs2::legged::visualization
