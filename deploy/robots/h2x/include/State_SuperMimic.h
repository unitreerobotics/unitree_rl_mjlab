#pragma once

// SuperMimic tracking state for H2X (25p9).
//
// Runs the policy_motion.onnx exported by the SuperMimic trainer:
//   inputs  obs[1,1590], time_step[1,1]  ->  output actions[1,23]
//   obs = 910 proprio history (10 frames, term-major:
//           projected_gravity 3 | base_ang_vel 3 | joint_pos - default 31 | joint_vel 31 | last_action 23)
//       + 680 goal = command 620 (10 future frames t+5i: joint_pos 31, joint_vel 31)
//                  + motion_anchor_ori_b 60 (10 frames rot6d of R_base^T * yaw_offset * R_ref)
// The 31-joint order, kp/kd, default pose and action scales are read from the ONNX metadata;
// the reference motion is read from the training npz (joint_pos / joint_vel / root_pos_w /
// root_quat_w / joint_names / fps). The 8 non-policy joints (wrists, head) follow the
// reference, as in training.

#include "FSM/FSMState.h"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <thread>

class State_SuperMimic : public FSMState
{
public:
    State_SuperMimic(int state_mode, std::string state_string);
    ~State_SuperMimic() override { exit(); }

    void enter() override;
    void run() override;
    void exit() override;

    static constexpr int kJoints     = 31;
    static constexpr int kActions    = 23;
    static constexpr int kHistory    = 10;
    static constexpr int kGoalFrames = 10;
    static constexpr int kGoalStride = 5;
    static constexpr int kPerFrame   = 3 + 3 + kJoints + kJoints + kActions;  // 91
    static constexpr int kHistoryDim = kHistory * kPerFrame;                  // 910
    static constexpr int kGoalDim    = kGoalFrames * (2 * kJoints + 6);       // 680
    static constexpr int kObsDim     = kHistoryDim + kGoalDim;                // 1590

private:
    void loadPolicy(const std::string& path);
    void loadMotion(const std::string& path);
    void policyLoop();
    void step();
    void openRecord();
    void writeRecord(const std::array<float, kJoints>& q_cmd_sdk, const std::array<float, kJoints>& q_sdk,
                     const std::array<float, kJoints>& tau_sdk, const float* ref, float ori_err_deg, float grav_z);

    // ---- policy (ONNX) ----
    // Sessions and reference motions are cached per file and shared by all SuperMimic states
    // (several motions usually come from one policy and one reference clip).
    std::shared_ptr<Ort::Session> session_;
    std::vector<std::string> input_names_, output_names_;
    int actions_output_ = -1;

    // ---- model contract (metadata order = training order) ----
    std::array<int, kJoints> sdk_of_{};        // metadata joint j -> SDK motor index
    std::array<float, kJoints> default_q_{};   // metadata order
    std::array<float, kJoints> kp_sdk_{}, kd_sdk_{};
    std::array<int, kActions> action_joint_{}; // action i -> metadata joint j
    std::array<float, kActions> action_scale_{};
    std::array<bool, kActions> direct_ref_{};  // action joint driven by the reference instead
    float clip_actions_ = 20.0f;

    // ---- reference motion (metadata joint order) ----
    struct RefMotion
    {
        int frames = 0;
        std::vector<float> q, dq, quat;  // frames x 31 / 31 / 4 (wxyz), metadata joint order
    };
    std::shared_ptr<const RefMotion> ref_;
    int frames_ = 0;

    // ---- configuration ----
    int start_frame_ = 0, play_frames_ = 0;
    float step_dt_ = 0.02f;
    float entry_blend_s_ = 0.5f;
    bool ref_safety_ = true;
    float ref_grav_z_ = -0.5f;
    int ref_fail_frames_ = 5, ref_grace_ticks_ = 25;
    float tilt_grav_z_ = -0.5f;
    bool hold_at_end_ = false;  // on_finish: hold -> keep the policy running on the last reference frame
    bool holding_ = false;
    std::string record_dir_;

    // ---- runtime (policy thread) ----
    int frame_ = 0, tick_ = 0, ref_fail_ = 0, blend_ticks_ = 0;
    bool history_filled_ = false;
    Eigen::Matrix3f yaw_offset_ = Eigen::Matrix3f::Identity();
    std::array<float, kJoints> q_enter_sdk_{};
    std::array<float, kHistoryDim> history_{};  // frame-major, oldest .. newest
    std::array<float, kObsDim> obs_{};
    std::array<float, kActions> last_action_{};
    FILE* record_fp_ = nullptr;

    // ---- shared with run() (1 kHz FSM thread) ----
    std::mutex target_mtx_;
    std::array<float, kJoints> q_target_sdk_{};
    std::atomic<bool> finished_{false}, fault_{false}, running_{false};
    std::thread policy_thread_;
};

REGISTER_FSM(State_SuperMimic)
