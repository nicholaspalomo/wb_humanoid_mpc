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

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

#include "absl/status/status.h"
#include "absl/time/time.h"
#include "gtest/gtest.h"

#include "legged_common_mpc_app/robot/RealtimeLoopRunner.h"
#include "robot_realtime/LoopTimingSnapshot.h"
#include "robot_realtime/PeriodicTimer.h"
#include "robot_runtime/robot_core/test/TestSupport.h"

/*
 * The realtime loop of the robot process: it paces its cycles on absolute
 * deadlines, counts the cycles that overran their period, passes the timing of
 * every reporting window to the communication thread, stops, and ends (without
 * terminating the process) when a cycle throws.
 */

namespace ocs2::legged {
namespace {

using std::chrono::milliseconds;
using std::chrono::nanoseconds;

/** How long a test waits for the loop to reach a state. */
constexpr absl::Duration kTimeout = absl::Seconds(5);

RealtimeLoopConfig loopConfig(nanoseconds period, nanoseconds window) {
  RealtimeLoopConfig config;
  config.period = period;
  config.reportingWindow = window;
  return config;
}

/** Busy-waits for `duration` (a cycle that computes rather than sleeps). */
void spinFor(nanoseconds duration) {
  const nanoseconds end = robot::realtime::monotonicNow() + duration;
  while (robot::realtime::monotonicNow() < end) {
  }
}

TEST(RealtimeLoopRunner, PacesTheCyclesOnAbsoluteDeadlines) {
  constexpr nanoseconds kPeriod = milliseconds(2);
  RealtimeLoopRunner runner(loopConfig(kPeriod, milliseconds(100)));
  // Half of every period spent computing: a loop that slept a whole period
  // after its work would start a cycle every 1.5 periods.
  ASSERT_TRUE(runner.start([kPeriod]() { spinFor(kPeriod / 2); }).ok());
  robot::realtime::LoopTimingSnapshot snapshot;
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return runner.takeTimingSnapshot(snapshot) && snapshot.window >= 2;
      },
      kTimeout));
  runner.stop();

  // On the deadline grid, every period of the window between its first and its
  // last cycle start held a cycle or a deadline the timer skipped (the overrun
  // policy skips the deadlines a late cycle missed), and the starts are late by
  // at most maxLatenessS. That holds however loaded the machine is, where the
  // loop's wall-clock time and the spacing of its cycles do not (CI's shared
  // runner took 1.7 times the grid's time, and most cycles skipped a deadline
  // in another run). A loop that slept a period after its work would leave
  // about a third of the window's periods unaccounted for.
  const double period = std::chrono::duration<double>(kPeriod).count();
  const double accountedPeriods =
      static_cast<double>(snapshot.windowCycles - 1 +
                          snapshot.windowMissedPeriods) +
      snapshot.maxLatenessS / period;
  EXPECT_GT(snapshot.windowCycles, 1u);
  EXPECT_LE(snapshot.windowDurationS / period, accountedPeriods + 1.0)
      << snapshot.windowCycles << " cycles and " << snapshot.windowMissedPeriods
      << " skipped deadlines in " << snapshot.windowDurationS << " s";
}

TEST(RealtimeLoopRunner, ReportsEveryWindowAndCountsTheOverruns) {
  constexpr nanoseconds kPeriod = milliseconds(2);
  RealtimeLoopRunner runner(loopConfig(kPeriod, milliseconds(50)));
  std::atomic<int> cycles{0};
  std::atomic<bool> overrun{false};
  robot::realtime::LoopTimingSnapshot snapshot;
  EXPECT_FALSE(runner.takeTimingSnapshot(snapshot))
      << "no window has closed before the loop runs";

  ASSERT_TRUE(runner
                  .start([&]() {
                    cycles.fetch_add(1);
                    if (overrun.load()) spinFor(milliseconds(3));
                  })
                  .ok());
  // A window of cycles that keep their period: no overrun.
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return runner.takeTimingSnapshot(snapshot) && snapshot.window >= 2;
      },
      kTimeout));
  EXPECT_EQ(snapshot.totalOverruns, 0u);
  EXPECT_NEAR(snapshot.targetPeriodS, 2.0e-3, 1.0e-12);
  EXPECT_GT(snapshot.windowCycles, 0u);

  // Cycles that compute for longer than the period: every one of them is an
  // overrun.
  overrun.store(true);
  const int overrunStart = cycles.load();
  ASSERT_TRUE(robot::waitUntil(
      [&]() { return cycles.load() >= overrunStart + 10; }, kTimeout));
  overrun.store(false);
  ASSERT_TRUE(robot::waitUntil(
      [&]() {
        return runner.takeTimingSnapshot(snapshot) &&
               snapshot.totalOverruns >= 9;
      },
      kTimeout));
  EXPECT_GE(snapshot.maxComputeTimeS, 3.0e-3);
  runner.stop();
}

TEST(RealtimeLoopRunner, StopsAfterTheCurrentCycleAndRunsNoMore) {
  RealtimeLoopRunner runner(loopConfig(milliseconds(1), milliseconds(1000)));
  std::atomic<int> cycles{0};
  ASSERT_TRUE(runner.start([&]() { cycles.fetch_add(1); }).ok());
  ASSERT_TRUE(robot::waitUntil([&]() { return cycles.load() >= 5; }, kTimeout));
  EXPECT_TRUE(runner.isRunning());
  runner.stop();
  EXPECT_FALSE(runner.isRunning());
  const int stoppedAt = cycles.load();
  std::this_thread::sleep_for(milliseconds(20));
  EXPECT_EQ(cycles.load(), stoppedAt);
  runner.stop();  // idempotent
}

TEST(RealtimeLoopRunner, RunsOnceAndRefusesWhatItCannotRun) {
  RealtimeLoopRunner runner(loopConfig(milliseconds(1), milliseconds(1000)));
  EXPECT_EQ(runner.start(/*cycle=*/nullptr).code(),
            absl::StatusCode::kInvalidArgument);
  ASSERT_TRUE(runner.start([]() {}).ok());
  EXPECT_EQ(runner.start([]() {}).code(),
            absl::StatusCode::kFailedPrecondition);
  runner.stop();

  RealtimeLoopRunner zeroPeriod(loopConfig(nanoseconds(0), milliseconds(1000)));
  EXPECT_EQ(zeroPeriod.start([]() {}).code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(RealtimeLoopRunner,
     AThreadSetUpTheProcessMayNotTakeIsReportedAndTheLoopRunsAnyway) {
  RealtimeLoopConfig config = loopConfig(milliseconds(1), milliseconds(1000));
  // A core that no machine has: the pinning step fails, and the loop runs
  // regardless.
  config.thread.cores = {100000};
  RealtimeLoopRunner runner(config);
  std::atomic<int> cycles{0};
  const absl::Status configured = runner.start([&]() { cycles.fetch_add(1); });
  EXPECT_FALSE(configured.ok());
  EXPECT_TRUE(robot::waitUntil([&]() { return cycles.load() >= 3; }, kTimeout));
  runner.stop();
}

TEST(RealtimeLoopRunner,
     ACycleThatThrowsEndsTheLoopAndRunsTheFaultFunctionOnce) {
  RealtimeLoopRunner runner(loopConfig(milliseconds(1), milliseconds(1000)));
  std::atomic<int> cycles{0};
  std::atomic<int> faults{0};
  std::atomic<std::thread::id> faultThread{};
  std::atomic<std::thread::id> cycleThread{};
  ASSERT_TRUE(
      runner
          .start(
              [&]() {
                cycleThread.store(std::this_thread::get_id());
                if (cycles.fetch_add(1) == 10)
                  throw std::runtime_error(
                      "contact estimator 'magic' reported 3 contact flags");
              },
              [&]() {
                faults.fetch_add(1);
                faultThread.store(std::this_thread::get_id());
              })
          .ok());
  ASSERT_TRUE(robot::waitUntil([&]() { return runner.faulted(); }, kTimeout));
  EXPECT_FALSE(runner.isRunning());
  const int ran = cycles.load();
  std::this_thread::sleep_for(milliseconds(20));
  EXPECT_EQ(cycles.load(), ran) << "no cycle after the one that threw";
  EXPECT_EQ(ran, 11);
  EXPECT_EQ(runner.cycles(), 10u) << "the cycle that threw is not counted";
  EXPECT_EQ(faults.load(), 1);
  EXPECT_EQ(faultThread.load(), cycleThread.load()) << "on the realtime thread";
  EXPECT_EQ(runner.faultMessage(),
            "contact estimator 'magic' reported 3 contact flags");
  runner.stop();
}

TEST(RealtimeLoopRunner,
     AnythingThrownIsCaughtAndAThrowingFaultFunctionStillEndsTheLoop) {
  RealtimeLoopRunner runner(loopConfig(milliseconds(1), milliseconds(1000)));
  ASSERT_TRUE(runner
                  .start([]() { throw 42; },
                         []() {
                           throw std::logic_error(
                               "the fault function must not throw");
                         })
                  .ok());
  ASSERT_TRUE(robot::waitUntil([&]() { return runner.faulted(); }, kTimeout));
  EXPECT_NE(runner.faultMessage().find("not a std::exception"),
            std::string::npos)
      << runner.faultMessage();
  runner.stop();
}

TEST(RealtimeLoopRunner, ALoopThatDoesNotThrowHasNoFault) {
  RealtimeLoopRunner runner(loopConfig(milliseconds(1), milliseconds(1000)));
  ASSERT_TRUE(runner.start([]() {}).ok());
  ASSERT_TRUE(
      robot::waitUntil([&]() { return runner.cycles() > 5; }, kTimeout));
  runner.stop();
  EXPECT_FALSE(runner.faulted());
  EXPECT_TRUE(runner.faultMessage().empty());
}

}  // namespace
}  // namespace ocs2::legged
