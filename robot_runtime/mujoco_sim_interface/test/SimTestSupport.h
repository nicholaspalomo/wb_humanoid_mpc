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

#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mujoco/mujoco.h"

#include "mujoco_sim_interface/MujocoSimInterface.h"
#include "mujoco_sim_interface/MujocoUtils.h"

/*
 * Scenes, files and simulators shared by the tests of this package.
 */

namespace robot::mujoco_sim_interface {

inline constexpr char kAtlasScenePath[] =
    "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.xml";
inline constexpr char kAtlasUrdfPath[] =
    "robot_models/drc_atlas/drc_atlas_description/urdf/atlas.urdf";

/** The hinge robot: a floating base with an arm on two hinges (a robot
 * description needs at least two joints). */
inline constexpr char kHingeUrdf[] = R"(
<robot name="hinge_robot">
  <link name="base"/>
  <link name="arm"/>
  <link name="hand"/>
  <joint name="hinge" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="10" velocity="1"/>
  </joint>
  <joint name="wrist" type="revolute">
    <parent link="arm"/><child link="hand"/><axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="10" velocity="1"/>
  </joint>
</robot>
)";

/** The hinge robot in MuJoCo, with one motor per hinge and no gantry weld,
 * colored so that every part of it stands out from the floor and the sky. */
inline constexpr char kHingeScene[] = R"(
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.3 0.3 0.3 1"/>
    <body name="base" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1" rgba="0.9 0.2 0.2 1"/>
      <body name="arm" pos="0 0 -0.2">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.1" rgba="0.2 0.9 0.2 1"/>
        <body name="hand" pos="0.3 0 0">
          <joint name="wrist" type="hinge" axis="0 1 0"/>
          <geom type="sphere" size="0.03" mass="0.05" rgba="0.2 0.2 0.9 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hinge_motor" joint="hinge"/>
    <motor name="wrist_motor" joint="wrist"/>
  </actuator>
</mujoco>
)";

/** Writes `content` to `name` in the test's temporary directory and returns its
 * path. */
std::string writeTestFile(absl::string_view name, absl::string_view content);

/** Writes kHingeUrdf to the test's temporary directory and returns its path. */
std::string hingeUrdfPath();

/** A simulator configuration of kHingeScene (no gantry weld, no contact
 * points, no visualizations) with the viewers `viewerNames`. */
MujocoSimConfig hingeSimConfig(std::vector<std::string> viewerNames);

/**
 * A simulator configuration of the shipped Atlas scene, contact detection on
 * both feet (so the contact timeline draws), held by the gantry weld, with the
 * viewers `viewerNames` and the visualizations `visualizations`.
 */
MujocoSimConfig atlasSimConfig(std::vector<std::string> viewerNames,
                               std::vector<std::string> visualizations);

/** Creates the simulator of `config` and the robot at `urdfPath`; ends the test
 * binary with the Status when that fails. */
std::unique_ptr<MujocoSimInterface> createSimOrDie(
    const MujocoSimConfig& config, absl::string_view urdfPath);

/** Takes `steps` physics steps of `sim`. */
void step(MujocoSimInterface& sim, int steps);

/** The number of physics steps of `sim` that cover `seconds`, rounded up. */
int stepsFor(const MujocoSimInterface& sim, double seconds);

/** Parses and compiles the MJCF `xml`; InvalidArgument with MuJoCo's message
 * when either fails. */
absl::StatusOr<MjModelPtr> compileXmlString(absl::string_view xml);

/**
 * An mjvScene of up to `maxGeoms` geoms of `model`, freed with the object.
 * `model` is read only by the constructor. Not thread-safe.
 */
class OwnedScene {
 public:
  OwnedScene(const mjModel* absl_nonnull model, int maxGeoms);
  OwnedScene(const OwnedScene&) = delete;
  OwnedScene& operator=(const OwnedScene&) = delete;
  OwnedScene(OwnedScene&&) = delete;
  OwnedScene& operator=(OwnedScene&&) = delete;
  ~OwnedScene();

  mjvScene& get() { return scene_; }

 private:
  mjvScene scene_ = {};
};

}  // namespace robot::mujoco_sim_interface
