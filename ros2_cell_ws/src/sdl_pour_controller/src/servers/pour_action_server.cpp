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

#include "sdl_pour_controller/servers/pour_action_server.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace sdl_pour_controller {

namespace {
// A goal BOUND left at 0 means "use the controller's value", the same
// convention Gripper.action uses for its optional grasp parameters.
double or_default(double requested, double fallback)
{
    return (std::isfinite(requested) && requested > 0.0) ? requested : fallback;
}
}  // namespace

rclcpp_action::GoalResponse FR5PourActionServer::handle_goal(
    const rclcpp_action::GoalUUID & /*uuid*/,
    std::shared_ptr<const PourAction::Goal> goal)
{
    if (goal->mode != PourAction::Goal::MODE_TO_WEIGHT &&
        goal->mode != PourAction::Goal::MODE_ALL) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: mode must be MODE_TO_WEIGHT (%u) or MODE_ALL (%u), got %u",
            action_name_.c_str(), static_cast<unsigned>(PourAction::Goal::MODE_TO_WEIGHT),
            static_cast<unsigned>(PourAction::Goal::MODE_ALL),
            static_cast<unsigned>(goal->mode));
        return rclcpp_action::GoalResponse::REJECT;
    }
    // Pouring everything out reads no scale: there is no amount to reach and
    // no empty receiver to check, so neither number is looked at.
    const bool drain = goal->mode == PourAction::Goal::MODE_ALL;
    if (!drain && (!std::isfinite(goal->target_grams) || goal->target_grams <= 0.0)) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: target_grams must be a positive number, got %f",
            action_name_.c_str(), goal->target_grams);
        return rclcpp_action::GoalResponse::REJECT;
    }
    // Zero is legal -- it means the stream lands on the bare pan -- but it is
    // never a DEFAULT, because the controller checks the scale against this
    // number before it tilts and a guessed vessel weight would turn that check
    // into a coin toss.
    // A little BELOW zero is legal too: the scale's zero drifts and it cannot be tared over
    // RS232, so an empty vessel on the pan can read under zero (2026-12-10 run_05: -0.05 g
    // with B on the pan, and the A -> B pour was rejected). The author: a small negative
    // reading should just start the pour. It is taken as the zero it is (the pour measures
    // from container_grams), so nothing is added to the pour.
    constexpr double kZeroDriftGrams = 0.5;
    if (!drain && (!std::isfinite(goal->container_grams) ||
                   goal->container_grams < -kZeroDriftGrams)) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: container_grams must be at least -%.1f g (the scale's zero "
            "drift), got %f. The scale cannot be tared over RS232, so this is the only zero "
            "the pour has", action_name_.c_str(), kZeroDriftGrams, goal->container_grams);
        return rclcpp_action::GoalResponse::REJECT;
    }
    if (goal->material != PourAction::Goal::MATERIAL_LIQUID &&
        goal->material != PourAction::Goal::MATERIAL_GRANULAR) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: material must be MATERIAL_LIQUID (%u) or MATERIAL_GRANULAR "
            "(%u), got %u", action_name_.c_str(),
            static_cast<unsigned>(PourAction::Goal::MATERIAL_LIQUID),
            static_cast<unsigned>(PourAction::Goal::MATERIAL_GRANULAR),
            static_cast<unsigned>(goal->material));
        return rclcpp_action::GoalResponse::REJECT;
    }
    // Refused rather than clamped. Out of range almost always means the caller
    // sent a physical quantity -- centipoise, a percentage -- and clamping that
    // to 1.0 would pour honey on water's profile without saying so.
    if (!std::isfinite(goal->flow_index) || goal->flow_index < 0.0 || goal->flow_index > 1.0) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: flow_index is a 0..1 position between this material class's "
            "two configured endpoints, not a physical unit; got %f",
            action_name_.c_str(), goal->flow_index);
        return rclcpp_action::GoalResponse::REJECT;
    }
    // Every optional bound is a SAFETY bound, so a negative or non-finite one is
    // refused rather than quietly replaced by the default: a caller that meant to
    // tighten a limit and mistyped it would otherwise get the loose one.
    for (const auto & [name, value] : {
            std::pair<const char *, double>{"max_tilt_rate", goal->max_tilt_rate},
            std::pair<const char *, double>{"max_tilt", goal->max_tilt},
            std::pair<const char *, double>{"tolerance", goal->tolerance},
            std::pair<const char *, double>{"timeout", goal->timeout}}) {
        if (!std::isfinite(value) || value < 0.0) {
            RCLCPP_ERROR(node_->get_logger(),
                "[%s] Goal rejected: %s must be zero (use the default) or positive, got %f",
                action_name_.c_str(), name, value);
            return rclcpp_action::GoalResponse::REJECT;
        }
    }
    if (goal->pour_direction != 0 && goal->pour_direction != 1 && goal->pour_direction != -1) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: pour_direction must be +1, -1, or 0 for the configured one; "
            "got %d", action_name_.c_str(), static_cast<int>(goal->pour_direction));
        return rclcpp_action::GoalResponse::REJECT;
    }
    if (!goal->pour_reference_joints.empty() &&
        (static_cast<int>(goal->pour_reference_joints.size()) != num_dof_ ||
         !std::all_of(goal->pour_reference_joints.begin(), goal->pour_reference_joints.end(),
                      [](double q) { return std::isfinite(q); }))) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: pour_reference_joints must be empty or %d finite joint "
            "positions; got %zu", action_name_.c_str(), num_dof_,
            goal->pour_reference_joints.size());
        return rclcpp_action::GoalResponse::REJECT;
    }
    // A grasp measured earlier is all or nothing: joints for every arm joint,
    // and a marker, all finite. Half of one would be a grasp nobody measured.
    if (!goal->grasp_joints.empty()) {
        const bool joints_ok = static_cast<int>(goal->grasp_joints.size()) == num_dof_ &&
            std::all_of(goal->grasp_joints.begin(), goal->grasp_joints.end(),
                        [](double q) { return std::isfinite(q); });
        const auto & m = goal->grasp_marker;
        if (!joints_ok || !std::isfinite(m.x) || !std::isfinite(m.y) || !std::isfinite(m.z)) {
            RCLCPP_ERROR(node_->get_logger(),
                "[%s] Goal rejected: grasp_joints must be empty (measure the grasp at the "
                "goal) or %d finite joint positions with a finite grasp_marker; got %zu",
                action_name_.c_str(), num_dof_, goal->grasp_joints.size());
            return rclcpp_action::GoalResponse::REJECT;
        }
    }
    // The receiver is where the caller perceived it, never a configured
    // stand-in: a goal that needs one and does not say is refused, and one that
    // says must say it whole.
    const auto & rim = goal->receiver_rim_center;
    const bool rim_given = !rim.empty();
    if (rim_given && (rim.size() != 3 ||
                      !std::all_of(rim.begin(), rim.end(),
                                   [](double v) { return std::isfinite(v); }))) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: receiver_rim_center must be empty or three finite numbers "
            "(the receiver's rim centre, base frame, metres); got %zu",
            action_name_.c_str(), rim.size());
        return rclcpp_action::GoalResponse::REJECT;
    }
    if (requires_receiver_ && !rim_given) {
        RCLCPP_ERROR(node_->get_logger(),
            "[%s] Goal rejected: this controller lays the pour out around the receiver "
            "(pour_geometry: measured), and the goal does not say where it is. Give "
            "receiver_rim_center -- the rim centre of the vessel poured into, as perception "
            "measured it, in the arm's base frame",
            action_name_.c_str());
        return rclcpp_action::GoalResponse::REJECT;
    }
    if (control_running_ || (goal_handle_ && goal_handle_->is_active())) {
        RCLCPP_WARN(node_->get_logger(), "[%s] Goal rejected: another pour is active",
            action_name_.c_str());
        return rclcpp_action::GoalResponse::REJECT;
    }
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
}

rclcpp_action::CancelResponse FR5PourActionServer::handle_cancel(
    const std::shared_ptr<PourGoalHandle> /*goal_handle*/)
{
    // Accepted, but the controller decides what happens next: a cancelled pour
    // still has to park the vessel before it stops.
    return rclcpp_action::CancelResponse::ACCEPT;
}

void FR5PourActionServer::handle_accepted(const std::shared_ptr<PourGoalHandle> goal_handle)
{
    goal_handle_ = goal_handle;
    const auto goal = goal_handle->get_goal();

    const bool drain = goal->mode == PourAction::Goal::MODE_ALL;
    bounds_.mode = goal->mode;
    bounds_.target_grams = drain ? 0.0 : goal->target_grams;
    bounds_.container_grams = drain ? 0.0 : goal->container_grams;
    bounds_.material = goal->material;
    bounds_.flow_index = goal->flow_index;
    // Left at zero on purpose when the goal does not set it: the material
    // profile's own tilt rate is the default, and the controller resolves that.
    bounds_.max_tilt_rate = goal->max_tilt_rate;
    // A granular bed pours from where a liquid has nearly finished (sugar from
    // ~0.72 rad, 2026-09-29), so its bound is its own when one is configured.
    const bool granular = goal->material == PourAction::Goal::MATERIAL_GRANULAR;
    // Emptying the vessel tips it as far as it takes, which is past any pour
    // to a weight.
    bounds_.max_tilt = or_default(goal->max_tilt,
        drain && drain_max_tilt_ > 0.0
            ? drain_max_tilt_
            : granular && granular_max_tilt_ > 0.0 ? granular_max_tilt_ : defaults_.max_tilt);
    bounds_.tolerance = or_default(goal->tolerance, defaults_.tolerance);
    // And it takes longer: a bed that stops at the park has to be crept back
    // over its angle of repose before a trim pulse pours anything.
    bounds_.timeout = or_default(goal->timeout,
        granular && granular_timeout_ > 0.0 ? granular_timeout_ : defaults_.timeout);
    bounds_.grasp_joints = goal->grasp_joints;
    bounds_.pour_direction = goal->pour_direction;
    bounds_.pour_reference_joints = goal->pour_reference_joints;
    bounds_.grasp_marker = {goal->grasp_marker.x, goal->grasp_marker.y, goal->grasp_marker.z};
    bounds_.receiver_rim_center = goal->receiver_rim_center;

    if (drain) {
        RCLCPP_INFO(node_->get_logger(),
            "[%s] Pouring all the %s out, no scale (tilt <= %.3f rad, timeout %.0f s)",
            action_name_.c_str(),
            bounds_.material == PourAction::Goal::MATERIAL_GRANULAR ? "granular media" : "liquid",
            bounds_.max_tilt, bounds_.timeout);
    } else {
        RCLCPP_INFO(node_->get_logger(),
            "[%s] Pouring %.1f g of %s (flow_index %.2f) into a %.2f g vessel "
            "(tol %.2f g, tilt <= %.3f rad, timeout %.0f s)",
            action_name_.c_str(), bounds_.target_grams,
            bounds_.material == PourAction::Goal::MATERIAL_GRANULAR ? "granular media" : "liquid",
            bounds_.flow_index, bounds_.container_grams, bounds_.tolerance, bounds_.max_tilt,
            bounds_.timeout);
    }
    if (bounds_.receiver_rim_center.size() == 3) {
        RCLCPP_INFO(node_->get_logger(), "[%s] Receiver rim centre (%.4f, %.4f, %.4f) m",
            action_name_.c_str(), bounds_.receiver_rim_center[0],
            bounds_.receiver_rim_center[1], bounds_.receiver_rim_center[2]);
    }

    initialized_ = false;
    control_running_ = true;
}

bool FR5PourActionServer::compute(const rclcpp::Time & /*current_time*/,
                                  cho_controller::fr5::FR5State & /*state*/)
{
    return control_running_ && goal_handle_ && goal_handle_->is_active();
}

bool FR5PourActionServer::is_canceling() const
{
    return goal_handle_ && goal_handle_->is_active() && goal_handle_->is_canceling();
}

void FR5PourActionServer::publish_feedback(double grams, double tilt, double elapsed,
                                           double flow_rate, std::uint8_t phase)
{
    if (!goal_handle_ || !goal_handle_->is_active()) {
        return;
    }
    feedback_msg_->current_grams = grams;
    feedback_msg_->tilt = tilt;
    feedback_msg_->elapsed = elapsed;
    feedback_msg_->flow_rate = flow_rate;
    feedback_msg_->phase = phase;
    goal_handle_->publish_feedback(feedback_msg_);
}

bool FR5PourActionServer::succeed(double grams, double peak_tilt, double elapsed,
                                  int trim_pulses, double measured_afterflow)
{
    if (!control_running_ || !goal_handle_ || !goal_handle_->is_active()) {
        return false;
    }
    if (bounds_.mode == PourAction::Goal::MODE_ALL) {
        RCLCPP_INFO(node_->get_logger(),
            "[%s] Poured everything out in %.1f s, peak tilt %.1f deg (nothing weighed)",
            action_name_.c_str(), elapsed, peak_tilt * 180.0 / M_PI);
    } else {
        RCLCPP_INFO(node_->get_logger(),
            "[%s] Poured %.2f g in %.1f s, peak tilt %.1f deg, %d trim pulse(s), "
            "tail measured at %.2f g",
            action_name_.c_str(), grams, elapsed, peak_tilt * 180.0 / M_PI, trim_pulses,
            measured_afterflow);
    }
    result_msg_->is_completed = true;
    result_msg_->final_grams = grams;
    result_msg_->peak_tilt = peak_tilt;
    result_msg_->elapsed = elapsed;
    result_msg_->trim_pulses = trim_pulses;
    result_msg_->measured_afterflow = measured_afterflow;
    result_msg_->message = "";
    goal_handle_->succeed(result_msg_);
    control_running_ = false;
    initialized_ = false;
    goal_handle_.reset();
    return true;
}

bool FR5PourActionServer::abort_active_goal(const std::string & reason, double grams,
                                            double peak_tilt, double elapsed, int trim_pulses,
                                            double measured_afterflow)
{
    if (!control_running_ || !goal_handle_ || !goal_handle_->is_active()) {
        return false;
    }
    RCLCPP_ERROR(node_->get_logger(), "[%s] Aborted: %s", action_name_.c_str(), reason.c_str());
    result_msg_->is_completed = false;
    result_msg_->final_grams = grams;
    result_msg_->peak_tilt = peak_tilt;
    result_msg_->elapsed = elapsed;
    result_msg_->trim_pulses = trim_pulses;
    result_msg_->measured_afterflow = measured_afterflow;
    result_msg_->message = reason;
    goal_handle_->abort(result_msg_);
    control_running_ = false;
    initialized_ = false;
    goal_handle_.reset();
    return true;
}

} // namespace sdl_pour_controller
