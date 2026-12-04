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

#include "robot_runtime/mujoco_sim_interface/test/SimTestSupport.h"

#include <cmath>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "gtest/gtest.h"
#include "mujoco/mujoco.h"

#include "mujoco_sim_interface/MujocoSimInterface.h"
#include "mujoco_sim_interface/MujocoUtils.h"

namespace robot::mujoco_sim_interface {

std::string writeTestFile(absl::string_view name, absl::string_view content) {
  const std::string path = absl::StrCat(testing::TempDir(), "/", name);
  std::ofstream(path) << content;
  return path;
}

std::string hingeUrdfPath() {
  return writeTestFile("hinge_robot.urdf", kHingeUrdf);
}

MujocoSimConfig hingeSimConfig(std::vector<std::string> viewerNames) {
  MujocoSimConfig config;
  config.scenePath = writeTestFile("hinge_scene.xml", kHingeScene);
  config.viewer.names = std::move(viewerNames);
  config.enableGantry = false;
  config.gantryHold = "kinematic_teleport";
  config.visualizations = {};
  return config;
}

MujocoSimConfig atlasSimConfig(std::vector<std::string> viewerNames,
                               std::vector<std::string> visualizations) {
  MujocoSimConfig config;
  config.scenePath = kAtlasScenePath;
  config.viewer.names = std::move(viewerNames);
  config.gantryHold = "weld_constraint";
  config.contactFrameNames = {"l_foot", "r_foot"};
  config.visualizations = std::move(visualizations);
  return config;
}

std::unique_ptr<MujocoSimInterface> createSimOrDie(
    const MujocoSimConfig& config, absl::string_view urdfPath) {
  absl::StatusOr<std::unique_ptr<MujocoSimInterface>> sim =
      MujocoSimInterface::Create(config, urdfPath);
  ABSL_CHECK_OK(sim);
  return *std::move(sim);
}

void step(MujocoSimInterface& sim, int steps) {
  for (int i = 0; i < steps; ++i) sim.simulationStep();
}

int stepsFor(const MujocoSimInterface& sim, double seconds) {
  return static_cast<int>(std::ceil(seconds / sim.getModel()->opt.timestep));
}

absl::StatusOr<MjModelPtr> compileXmlString(absl::string_view xml) {
  constexpr int kErrorSize = 1000;
  char error[kErrorSize] = "";
  const MjSpecPtr spec(mj_parseXMLString(std::string(xml).c_str(),
                                         /*vfs=*/nullptr, error, kErrorSize));
  if (spec == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("mj_parseXMLString: ", error));
  }
  MjModelPtr model(mj_compile(spec.get(), /*vfs=*/nullptr));
  if (model == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("mj_compile: ", mjs_getError(spec.get())));
  }
  return model;
}

OwnedScene::OwnedScene(const mjModel* absl_nonnull model, int maxGeoms) {
  mjv_defaultScene(&scene_);
  mjv_makeScene(model, &scene_, maxGeoms);
}

OwnedScene::~OwnedScene() {
  mjv_freeScene(&scene_);
}

}  // namespace robot::mujoco_sim_interface
