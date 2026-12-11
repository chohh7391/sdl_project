// Copyright 2026 Hyunho Cho
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "sdl_pour_controller/pour/drain_law.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <utility>

namespace sdl_pour_controller {
namespace pour {

namespace {
double deg(double rad) { return rad * 180.0 / M_PI; }
}  // namespace

bool DrainConfig::validate(std::string & why) const
{
    const std::pair<const char *, double> positives[] = {
        {"tilt_rate", tilt_rate},
        {"end_tilt", end_tilt},
        {"return_tilt_rate", return_tilt_rate},
        {"tilt_epsilon", tilt_epsilon},
    };
    for (const auto & [name, value] : positives) {
        if (!std::isfinite(value) || value <= 0.0) {
            std::ostringstream os;
            os << "drain." << name << " must be finite and positive (got " << value << ')';
            why = os.str();
            return false;
        }
    }
    if (!std::isfinite(hold_sec) || hold_sec < 0.0) {
        std::ostringstream os;
        os << "drain.hold_sec must be zero or positive seconds (got " << hold_sec << ')';
        why = os.str();
        return false;
    }
    if (end_tilt > M_PI) {
        std::ostringstream os;
        os << "drain.end_tilt is a tilt from the carried attitude and cannot pass pi (got "
           << end_tilt << " rad)";
        why = os.str();
        return false;
    }
    return true;
}

bool DrainLaw::configure(const DrainConfig & config, std::string & why)
{
    if (!config.validate(why)) {
        return false;
    }
    config_ = config;
    return true;
}

void DrainLaw::begin(const PourRequest & request, double now)
{
    rate_ = config_.tilt_rate;
    if (std::isfinite(request.max_tilt_rate) && request.max_tilt_rate > 0.0) {
        rate_ = std::min(rate_, request.max_tilt_rate);
    }
    end_ = (std::isfinite(request.max_tilt) && request.max_tilt > 0.0) ? request.max_tilt
                                                                        : config_.end_tilt;
    timeout_ = request.timeout;
    started_ = now;
    held_since_ = std::numeric_limits<double>::quiet_NaN();
    cancelled_ = false;
    phase_ = PourPhase::Bulk;
    report_ = PourReport{};
    report_.poured_grams = std::numeric_limits<double>::quiet_NaN();
    report_.measured_afterflow = std::numeric_limits<double>::quiet_NaN();
    report_.effective_tolerance = std::numeric_limits<double>::quiet_NaN();
}

PourCommand DrainLaw::finish(bool success, const std::string & message)
{
    phase_ = PourPhase::Done;
    PourCommand cmd;
    cmd.phase = phase_;
    cmd.finished = true;
    cmd.success = success;
    cmd.message = message;
    return cmd;
}

PourCommand DrainLaw::update(const PourObservation & observation)
{
    std::ostringstream os;
    os << std::fixed << std::setprecision(1);
    if (cancelled_) {
        os << "the goal was cancelled at " << deg(observation.tilt) << " deg of the "
           << deg(end_) << " deg end tilt";
        return finish(false, os.str());
    }

    const bool reached = observation.tilt >= end_ - config_.tilt_epsilon;
    // The arm has shown it gets no further than this from the pose it started
    // in. Waiting at that bound would never reach end_.
    const bool pinned = !reached && std::isfinite(observation.reach) &&
                        observation.tilt >= observation.reach - config_.tilt_epsilon;
    if (pinned) {
        os << "the arm reaches only " << deg(observation.reach) << " deg of the " << deg(end_)
           << " deg end tilt from this pose; the vessel was not tipped far enough to empty";
        return finish(false, os.str());
    }

    if (reached && !std::isfinite(held_since_)) {
        held_since_ = observation.now;
        phase_ = PourPhase::Settle;
    }
    if (std::isfinite(held_since_)) {
        if (observation.now - held_since_ >= config_.hold_sec) {
            return finish(true, "");
        }
    } else if (timeout_ > 0.0 && observation.now - started_ > timeout_) {
        os << "timed out after " << std::setprecision(0) << timeout_ << " s at "
           << std::setprecision(1) << deg(observation.tilt) << " deg of the " << deg(end_)
           << " deg end tilt";
        return finish(false, os.str());
    }

    PourCommand cmd;
    cmd.phase = phase_;
    // Going to end_ and stopping there at rest; once there the same command
    // holds it.
    cmd.tilt_rate = rate_;
    cmd.target_tilt = end_;
    return cmd;
}

} // namespace pour
} // namespace sdl_pour_controller
