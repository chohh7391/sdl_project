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

#pragma once

#include <limits>
#include <string>

#include "sdl_pour_controller/pour/pour_types.hpp"

namespace sdl_pour_controller {
namespace pour {

/**
 * How a pour-everything goal tips the vessel.
 */
struct DrainConfig {
    //: Tilt rate on the way down to end_tilt [rad/s]. A goal's max_tilt_rate
    //: caps it, never raises it.
    double tilt_rate{0.1};
    //: Tilt a goal that sets no max_tilt drains to [rad], from the carried
    //: attitude. The action server hands it out as the goal's bound; the law
    //: itself drains to whatever bound the request carries.
    double end_tilt{1.75};
    //: How long the vessel is held at its end tilt before it is turned back,
    //: for the last of the liquid to run off the lip [s].
    double hold_sec{3.0};
    //: Rate the vessel is turned back upright at once it has drained [rad/s].
    double return_tilt_rate{0.2};
    //: Within this of the end tilt counts as there [rad].
    double tilt_epsilon{0.002};

    [[nodiscard]] bool validate(std::string & why) const;
};

/**
 * Pour everything out: no scale.
 *
 * The other laws pour to a weight and spend their effort deciding when to
 * stop. This one is for a transfer that empties the source -- the receiver is
 * not on the scale, and nothing is measured. It tips the vessel at a fixed rate
 * to the request's max_tilt, holds it there for hold_sec, and finishes. The
 * controller then turns it back upright as it does after any pour.
 *
 * Nothing it reports is a weight: poured_grams and baseline_grams are NaN, so
 * a result can never be read as a measured amount.
 *
 * It finishes as a failure, still turning the vessel back, when the arm cannot
 * reach the end tilt (obs.reach, the controller's word for a blocked tilt), when
 * the request's timeout runs out on the way down, or when the goal is
 * cancelled. A vessel that only got part of the way has not been emptied, and
 * the result has to say so.
 */
class DrainLaw : public PourLaw
{
public:
    bool configure(const DrainConfig & config, std::string & why);

    void begin(const PourRequest & request, double now) override;
    void cancel() override { cancelled_ = true; }
    PourCommand update(const PourObservation & observation) override;

    [[nodiscard]] const PourReport & report() const override { return report_; }
    [[nodiscard]] double settle_hold() const override { return 1.0; }
    [[nodiscard]] double baseline_grams() const override
    {
        return std::numeric_limits<double>::quiet_NaN();
    }
    [[nodiscard]] PourPhase phase() const override { return phase_; }
    [[nodiscard]] const char * name() const override { return "drain"; }
    [[nodiscard]] double return_tilt_rate() const override { return config_.return_tilt_rate; }

    [[nodiscard]] const DrainConfig & config() const { return config_; }
    //: The rate and end tilt this goal runs at, after the request's caps.
    [[nodiscard]] double rate() const { return rate_; }
    [[nodiscard]] double end_tilt() const { return end_; }

private:
    PourCommand finish(bool success, const std::string & message);

    DrainConfig config_;
    PourReport report_;
    PourPhase phase_{PourPhase::Verify};
    double rate_{0.0};
    double end_{0.0};
    double timeout_{0.0};
    double started_{0.0};
    //: When the end tilt was reached; NaN until it is.
    double held_since_{std::numeric_limits<double>::quiet_NaN()};
    bool cancelled_{false};
};

} // namespace pour
} // namespace sdl_pour_controller
