#include "State_SuperMimic.h"


#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <sstream>

namespace
{
// Unitree SDK motor order for H2X: legs 12, waist 3, left arm 4 + wrist 3,
// right arm 4 + wrist 3, head pitch, head yaw.
const char* const kSdkNames[31] = {
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    "head_pitch_joint", "head_yaw_joint",
};

int sdkIndex(const std::string& name)
{
    for (int i = 0; i < 31; ++i)
        if (name == kSdkNames[i])
            return i;
    return -1;
}

std::vector<std::string> splitCsv(const std::string& s)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        out.push_back(item);
    return out;
}

std::vector<float> splitFloats(const std::string& s)
{
    std::vector<float> out;
    for (const auto& t : splitCsv(s))
        out.push_back(std::stof(t));
    return out;
}

// Minimal reader for numpy .npz files written by np.savez (stored entries, ZIP64 headers).
// Supports little-endian float32/float64 and fixed-width unicode ('<U') arrays.
struct NpyArray
{
    std::string descr;            // e.g. "<f4", "<U26"
    bool fortran = false;         // column-major storage (np.asfortranarray / transposed views)
    std::vector<size_t> shape;
    std::vector<char> data;
    size_t count() const
    {
        size_t n = 1;
        for (auto d : shape)
            n *= d;
        return n;
    }
};

NpyArray npzLoad(const std::string& fname, const std::string& var)
{
    FILE* fp = std::fopen(fname.c_str(), "rb");
    if (!fp)
        throw std::runtime_error("npz: cannot open " + fname);
    auto fail = [&](const std::string& why) {
        if (fp)
        {
            std::fclose(fp);
            fp = nullptr;
        }
        throw std::runtime_error("npz " + fname + ": " + why);
    };
    while (true)
    {
        unsigned char h[30];
        if (std::fread(h, 1, 30, fp) != 30 || h[0] != 'P' || h[1] != 'K' || h[2] != 0x03 || h[3] != 0x04)
            fail("member '" + var + "' not found");
        const uint16_t method = h[8] | (h[9] << 8), name_len = h[26] | (h[27] << 8), extra_len = h[28] | (h[29] << 8);
        uint64_t size = static_cast<uint32_t>(h[18] | (h[19] << 8) | (h[20] << 16) | (static_cast<uint32_t>(h[21]) << 24));
        std::string name(name_len, ' ');
        std::vector<unsigned char> extra(extra_len);
        if (std::fread(&name[0], 1, name_len, fp) != name_len || std::fread(extra.data(), 1, extra_len, fp) != extra_len)
            fail("truncated header");
        if (size == 0xFFFFFFFFu)  // ZIP64: sizes live in extra field 0x0001 (uncompressed, compressed)
            for (size_t k = 0; k + 4 <= extra.size();)
            {
                const uint16_t id = extra[k] | (extra[k + 1] << 8), len = extra[k + 2] | (extra[k + 3] << 8);
                if (id == 0x0001 && len >= 16)
                {
                    std::memcpy(&size, &extra[k + 4 + 8], 8);  // compressed size (== uncompressed when stored)
                    break;
                }
                k += 4 + len;
            }
        const uint16_t flags = h[6] | (h[7] << 8);
        if ((flags & 0x0008u) && size == 0)
            fail("ZIP data descriptors are not supported");
        if (name != var + ".npy")
        {
            if (std::fseek(fp, static_cast<long>(size), SEEK_CUR) != 0)
                fail("truncated archive while skipping " + name);
            continue;
        }
        if (method != 0)
            fail(var + " must be stored uncompressed (np.savez, not savez_compressed)");
        std::vector<char> buf(size);
        if (std::fread(buf.data(), 1, size, fp) != size)
            fail("truncated " + var);
        std::fclose(fp);
        fp = nullptr;
        if (buf.size() < 10 || std::memcmp(buf.data(), "\x93NUMPY", 6) != 0)
            fail("invalid .npy header in " + var);
        const uint8_t major = static_cast<unsigned char>(buf[6]);
        size_t hdr_off = 0, hlen = 0;
        if (major == 1)
        {
            hdr_off = 10;
            hlen = static_cast<unsigned char>(buf[8]) | (static_cast<unsigned char>(buf[9]) << 8);
        }
        else if (major == 2 || major == 3)
        {
            if (buf.size() < 12)
                fail("truncated .npy v2/v3 header in " + var);
            hdr_off = 12;
            hlen = static_cast<uint32_t>(static_cast<unsigned char>(buf[8])) |
                   (static_cast<uint32_t>(static_cast<unsigned char>(buf[9])) << 8) |
                   (static_cast<uint32_t>(static_cast<unsigned char>(buf[10])) << 16) |
                   (static_cast<uint32_t>(static_cast<unsigned char>(buf[11])) << 24);
        }
        else
            fail("unsupported .npy version in " + var);
        if (hlen > buf.size() - hdr_off)
            fail("truncated .npy header in " + var);
        const std::string header(buf.data() + hdr_off, hlen);
        NpyArray a;
        const auto d_key = header.find("'descr'");
        const auto q0 = (d_key == std::string::npos) ? std::string::npos : header.find('\'', d_key + 7);
        const auto q1 = (q0 == std::string::npos) ? std::string::npos : header.find('\'', q0 + 1);
        const auto sh_key = header.find("'shape'");
        const auto s0 = (sh_key == std::string::npos) ? std::string::npos : header.find('(', sh_key);
        const auto s1 = (s0 == std::string::npos) ? std::string::npos : header.find(')', s0 + 1);
        if (q1 == std::string::npos || s1 == std::string::npos)
            fail("malformed .npy header in " + var);
        a.descr = header.substr(q0 + 1, q1 - q0 - 1);
        a.fortran = header.find("'fortran_order': True") != std::string::npos;
        std::stringstream ss(header.substr(s0 + 1, s1 - s0 - 1));
        std::string tok;
        while (std::getline(ss, tok, ','))
            if (tok.find_first_not_of(' ') != std::string::npos)
                a.shape.push_back(std::stoul(tok));
        a.data.assign(buf.begin() + static_cast<std::ptrdiff_t>(hdr_off + hlen), buf.end());
        return a;
    }
}

std::vector<float> npyFloats(const NpyArray& a)
{
    std::vector<float> out(a.count());
    if (a.descr == "<f4" && a.data.size() / 4 >= out.size())
    {
        if (!out.empty())
            std::memcpy(out.data(), a.data.data(), out.size() * 4);
    }
    else if (a.descr == "<f8" && a.data.size() / 8 >= out.size())
        for (size_t i = 0; i < out.size(); ++i)
        {
            double v;
            std::memcpy(&v, a.data.data() + i * 8, 8);
            out[i] = static_cast<float>(v);
        }
    else if (a.descr == "<i4" && a.data.size() / 4 >= out.size())
        for (size_t i = 0; i < out.size(); ++i)
        {
            int32_t v;
            std::memcpy(&v, a.data.data() + i * 4, 4);
            out[i] = static_cast<float>(v);
        }
    else if (a.descr == "<i8" && a.data.size() / 8 >= out.size())
        for (size_t i = 0; i < out.size(); ++i)
        {
            int64_t v;
            std::memcpy(&v, a.data.data() + i * 8, 8);
            out[i] = static_cast<float>(v);
        }
    else
        throw std::runtime_error("npz: unsupported dtype or truncated data for " + a.descr);
    if (a.fortran && a.shape.size() == 2)
    {
        // column-major (rows, cols) -> row-major
        const size_t rows = a.shape[0], cols = a.shape[1];
        std::vector<float> rm(out.size());
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                rm[r * cols + c] = out[c * rows + r];
        out.swap(rm);
    }
    else if (a.fortran && a.shape.size() > 2)
        throw std::runtime_error("npz: fortran order only supported for 1-D/2-D arrays");
    return out;
}

std::vector<std::string> npyStrings(const NpyArray& a)
{
    if (a.descr.rfind("<U", 0) != 0)
        throw std::runtime_error("npz: expected unicode array, got " + a.descr);
    const size_t chars = std::stoul(a.descr.substr(2)), n = a.count();
    if (chars > 0 && n > a.data.size() / 4 / chars)
        throw std::runtime_error("npz: truncated unicode array");
    std::vector<std::string> out;
    for (size_t i = 0; i < n; ++i)
    {
        std::string str;
        for (size_t c = 0; c < chars && a.data[(i * chars + c) * 4]; ++c)
            str.push_back(a.data[(i * chars + c) * 4]);
        out.push_back(str);
    }
    return out;
}

float smoothstep(float x)
{
    x = std::clamp(x, 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

float yawOf(const Eigen::Matrix3f& r) { return std::atan2(r(1, 0), r(0, 0)); }

Eigen::Matrix3f refRotation(const float* q) { return Eigen::Quaternionf(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix(); }
}  // namespace

State_SuperMimic::State_SuperMimic(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    // Settings = FSM.SuperMimic_common (shared by all SuperMimic states) overlaid with the
    // state's own block, so several motions only list what differs (motion, policy, frames).
    YAML::Node cfg(YAML::NodeType::Map);
    if (const auto common = param::config["FSM"]["SuperMimic_common"]; common && common.IsMap())
        for (const auto& it : common)
            cfg[it.first.as<std::string>()] = YAML::Clone(it.second);
    for (const auto& it : param::config["FSM"][state_string])
        cfg[it.first.as<std::string>()] = YAML::Clone(it.second);
    auto resolve = [](std::string p) {
        std::filesystem::path path(p);
        return (path.is_absolute() ? path : param::proj_dir / path).string();
    };

    start_frame_ = cfg["start_frame"].as<int>(0);
    play_frames_ = cfg["play_frames"].as<int>(0);
    entry_blend_s_ = cfg["entry_blend_s"].as<float>(0.5f);
    clip_actions_ = cfg["clip_actions"].as<float>(20.0f);
    ref_safety_ = cfg["ref_deviation"]["enable"].as<bool>(true);
    ref_grav_z_ = cfg["ref_deviation"]["grav_z"].as<float>(-0.5f);
    ref_fail_frames_ = cfg["ref_deviation"]["frames"].as<int>(5);
    ref_grace_ticks_ = cfg["ref_deviation"]["grace_ticks"].as<int>(25);
    tilt_grav_z_ = cfg["tilt_grav_z"].as<float>(-0.5f);
    const auto on_finish = cfg["on_finish"].as<std::string>("end_state");
    if (on_finish != "end_state" && on_finish != "hold")
        throw std::runtime_error("SuperMimic: on_finish must be 'end_state' or 'hold'");
    hold_at_end_ = on_finish == "hold";
    if (cfg["record_dir"])
        record_dir_ = resolve(cfg["record_dir"].as<std::string>());

    loadPolicy(resolve(cfg["policy"].as<std::string>()));
    loadMotion(resolve(cfg["motion_file"].as<std::string>()));

    if (start_frame_ < 0 || start_frame_ >= frames_ || play_frames_ < 0 || play_frames_ > frames_ - start_frame_)
        throw std::runtime_error("SuperMimic: start_frame/play_frames out of range");
    if (play_frames_ == 0)
        play_frames_ = frames_ - start_frame_;

    // Joints driven straight from the reference instead of the policy action.
    if (cfg["direct_reference_joints"])
        for (const auto& n : cfg["direct_reference_joints"].as<std::vector<std::string>>())
        {
            bool found = false;
            for (int i = 0; i < kActions; ++i)
                if (kSdkNames[sdk_of_[action_joint_[i]]] == n)
                    direct_ref_[i] = found = true;
            if (!found)
                throw std::runtime_error("SuperMimic: direct_reference_joints: not a policy joint: " + n);
        }
    // PD gain overrides {joint: [kp, kd]} on top of the training gains.
    if (cfg["gain_override"])
        for (const auto& it : cfg["gain_override"])
        {
            const auto name = it.first.as<std::string>();
            const auto kpkd = it.second.as<std::vector<float>>();
            const int sdk = sdkIndex(name);
            if (sdk < 0 || kpkd.size() != 2)
                throw std::runtime_error("SuperMimic: bad gain_override for " + name);
            kp_sdk_[sdk] = kpkd[0];
            kd_sdk_[sdk] = kpkd[1];
        }

    const std::string end_state = cfg["end_state"].as<std::string>("FixStand");
    registered_checks.emplace_back([this]() { return fault_.load(); }, FSMStringMap.right.at("Passive"));
    registered_checks.emplace_back([this]() { return finished_.load(); }, FSMStringMap.right.at(end_state));

    spdlog::info("SuperMimic: motion {} frames, playing [{}, {}) = {:.1f}s, end -> {}", frames_, start_frame_,
                 start_frame_ + play_frames_, play_frames_ * step_dt_, end_state);
}

void State_SuperMimic::loadPolicy(const std::string& path)
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "supermimic");
    static std::map<std::string, std::shared_ptr<Ort::Session>> cache;
    auto& cached = cache[std::filesystem::weakly_canonical(path).string()];
    if (!cached)
    {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
        cached = std::make_shared<Ort::Session>(env, path.c_str(), opts);
    }
    session_ = cached;
    Ort::AllocatorWithDefaultOptions alloc;
    for (size_t i = 0; i < session_->GetInputCount(); ++i)
        input_names_.push_back(session_->GetInputNameAllocated(i, alloc).get());
    for (size_t i = 0; i < session_->GetOutputCount(); ++i)
    {
        output_names_.push_back(session_->GetOutputNameAllocated(i, alloc).get());
        if (output_names_.back() == "actions")
            actions_output_ = static_cast<int>(i);
    }
    if (input_names_ != std::vector<std::string>{"obs", "time_step"} || actions_output_ < 0)
        throw std::runtime_error("SuperMimic: unexpected ONNX inputs/outputs");
    const auto obs_shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (obs_shape.back() != kObsDim)
        throw std::runtime_error("SuperMimic: obs dim mismatch");

    auto meta = session_->GetModelMetadata();
    auto get = [&](const char* key) {
        auto v = meta.LookupCustomMetadataMapAllocated(key, alloc);
        if (!v)
            throw std::runtime_error(std::string("SuperMimic: ONNX metadata missing ") + key);
        return std::string(v.get());
    };
    if (get("observation_names") != "projected_gravity,base_ang_vel,joint_pos,joint_vel,actions,command,motion_anchor_ori_b")
        throw std::runtime_error("SuperMimic: unexpected observation_names");
    const auto names = splitCsv(get("joint_names"));
    const auto kp = splitFloats(get("joint_stiffness"));
    const auto kd = splitFloats(get("joint_damping"));
    const auto q0 = splitFloats(get("default_joint_pos"));
    const auto scale = splitFloats(get("action_scale"));
    if (names.size() != kJoints || kp.size() != kJoints || kd.size() != kJoints || q0.size() != kJoints ||
        scale.size() != kActions)
        throw std::runtime_error("SuperMimic: metadata size mismatch");

    int a = 0;
    for (int j = 0; j < kJoints; ++j)
    {
        const int sdk = sdkIndex(names[j]);
        if (sdk < 0)
            throw std::runtime_error("SuperMimic: unknown joint " + names[j]);
        sdk_of_[j] = sdk;
        default_q_[j] = q0[j];
        kp_sdk_[sdk] = kp[j];
        kd_sdk_[sdk] = kd[j];
        // policy joints = every joint except wrists and head, in metadata order (training CTRL_DOF_NAMES)
        if (names[j].find("wrist") == std::string::npos && names[j].find("head") == std::string::npos)
        {
            if (a >= kActions)
                throw std::runtime_error("SuperMimic: too many policy joints");
            action_joint_[a] = j;
            action_scale_[a] = scale[a];
            ++a;
        }
    }
    if (a != kActions)
        throw std::runtime_error("SuperMimic: policy joint count mismatch");
    spdlog::info("SuperMimic: loaded {} (run {})", path, get("run_path"));
}

void State_SuperMimic::loadMotion(const std::string& path)
{
    static std::map<std::string, std::shared_ptr<const RefMotion>> cache;
    auto& cached = cache[std::filesystem::weakly_canonical(path).string()];
    if (!cached)
    {
        auto m = std::make_shared<RefMotion>();
        const NpyArray jp = npzLoad(path, "joint_pos");
        if (jp.shape.size() != 2 || jp.shape[1] != kJoints)
            throw std::runtime_error("SuperMimic: npz joint_pos must be [N, 31]");
        m->frames = static_cast<int>(jp.shape[0]);
        m->q = npyFloats(jp);
        m->dq = npyFloats(npzLoad(path, "joint_vel"));
        m->quat = npyFloats(npzLoad(path, "root_quat_w"));
        if (m->dq.size() != m->q.size() || m->quat.size() != static_cast<size_t>(m->frames) * 4)
            throw std::runtime_error("SuperMimic: npz array sizes inconsistent");
        const auto fps_arr = npyFloats(npzLoad(path, "fps"));
        if (fps_arr.empty())
            throw std::runtime_error("SuperMimic: npz fps array is empty");
        const float fps = fps_arr[0];
        if (std::abs(fps * step_dt_ - 1.0f) > 1e-3f)
            throw std::runtime_error("SuperMimic: motion fps must be 50");
        const auto names = npyStrings(npzLoad(path, "joint_names"));
        if (names.size() != static_cast<size_t>(kJoints))
            throw std::runtime_error("SuperMimic: npz joint_names must have " + std::to_string(kJoints) +
                                     " entries, got " + std::to_string(names.size()));
        for (int j = 0; j < kJoints; ++j)
            if (names[j] != kSdkNames[sdk_of_[j]])
                throw std::runtime_error("SuperMimic: npz joint order differs from ONNX metadata at " + names[j]);
        spdlog::info("SuperMimic: motion {} ({} frames, {:.1f}s)", path, m->frames, m->frames / fps);
        cached = m;
    }
    ref_ = cached;
    frames_ = ref_->frames;
}

void State_SuperMimic::enter()
{
    exit();  // stop a previous run if any
    finished_ = false;
    fault_ = false;
    frame_ = start_frame_;
    tick_ = ref_fail_ = 0;
    holding_ = false;
    history_filled_ = false;
    last_action_.fill(0.0f);
    blend_ticks_ = std::max(0, static_cast<int>(std::lround(entry_blend_s_ / step_dt_)));

    Eigen::Matrix3f current;
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        const auto& q = lowstate->msg_.imu_state().quaternion();
        current = Eigen::Quaternionf(q[0], q[1], q[2], q[3]).normalized().toRotationMatrix();
        for (int sdk = 0; sdk < kJoints; ++sdk)
            q_enter_sdk_[sdk] = lowstate->msg_.motor_state()[sdk].q();
    }
    // align the reference heading with the robot (training resets the robot onto the reference)
    const Eigen::Matrix3f reference = refRotation(&ref_->quat[static_cast<size_t>(start_frame_) * 4]);
    yaw_offset_ = Eigen::AngleAxisf(yawOf(current) - yawOf(reference), Eigen::Vector3f::UnitZ()).toRotationMatrix();

    {
        std::lock_guard<std::mutex> lock(target_mtx_);
        q_target_sdk_ = q_enter_sdk_;
    }
    lowcmd->lock();
    for (int sdk = 0; sdk < kJoints; ++sdk)
    {
        auto& m = lowcmd->msg_.motor_cmd()[sdk];
        m.q() = q_enter_sdk_[sdk];
        m.dq() = 0.0f;
        m.tau() = 0.0f;
        m.kp() = kp_sdk_[sdk];
        m.kd() = kd_sdk_[sdk];
    }
    lowcmd->unlock();

    openRecord();
    running_ = true;
    policy_thread_ = std::thread([this] { policyLoop(); });
    spdlog::info("SuperMimic: start frame {} ({:.1f}s), blend {} ticks", start_frame_, start_frame_ * step_dt_, blend_ticks_);
}

void State_SuperMimic::exit()
{
    running_ = false;
    if (policy_thread_.joinable())
        policy_thread_.join();
    if (record_fp_)
    {
        std::fclose(record_fp_);
        record_fp_ = nullptr;
    }
}

void State_SuperMimic::run()
{
    // lowcmd is locked by pre_run(); kp/kd were set in enter()
    std::lock_guard<std::mutex> lock(target_mtx_);
    for (int sdk = 0; sdk < kJoints; ++sdk)
        lowcmd->msg_.motor_cmd()[sdk].q() = q_target_sdk_[sdk];
}

void State_SuperMimic::policyLoop()
{
    using clock = std::chrono::steady_clock;
    const auto dt = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(step_dt_));
    auto next = clock::now();
    while (running_ && !finished_ && !fault_)
    {
        try
        {
            step();
        }
        catch (const std::exception& e)
        {
            spdlog::error("SuperMimic fault: {}", e.what());
            fault_ = true;
            break;
        }
        next += dt;
        std::this_thread::sleep_until(next);
    }
}

void State_SuperMimic::step()
{
    // ---- robot state snapshot ----
    Eigen::Quaternionf quat;
    Eigen::Vector3f gyro;
    std::array<float, kJoints> q_sdk{}, dq_sdk{}, tau_sdk{};
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        const auto& imu = lowstate->msg_.imu_state();
        quat = Eigen::Quaternionf(imu.quaternion()[0], imu.quaternion()[1], imu.quaternion()[2], imu.quaternion()[3]);
        gyro = Eigen::Vector3f(imu.gyroscope()[0], imu.gyroscope()[1], imu.gyroscope()[2]);
        for (int sdk = 0; sdk < kJoints; ++sdk)
        {
            q_sdk[sdk] = lowstate->msg_.motor_state()[sdk].q();
            dq_sdk[sdk] = lowstate->msg_.motor_state()[sdk].dq();
            tau_sdk[sdk] = lowstate->msg_.motor_state()[sdk].tau_est();
        }
    }
    const Eigen::Matrix3f rot = quat.normalized().toRotationMatrix();
    if (!rot.allFinite())
        throw std::runtime_error("non-finite IMU orientation");

    // ---- 91-d proprio frame (metadata joint order) ----
    std::array<float, kPerFrame> f{};
    const Eigen::Vector3f gravity = rot.transpose() * Eigen::Vector3f(0.0f, 0.0f, -1.0f);
    f[0] = gravity.x(); f[1] = gravity.y(); f[2] = gravity.z();
    f[3] = gyro.x(); f[4] = gyro.y(); f[5] = gyro.z();
    for (int j = 0; j < kJoints; ++j)
    {
        f[6 + j] = q_sdk[sdk_of_[j]] - default_q_[j];
        f[6 + kJoints + j] = dq_sdk[sdk_of_[j]];
    }
    for (int i = 0; i < kActions; ++i)
        f[6 + 2 * kJoints + i] = last_action_[i];

    if (!history_filled_)
    {
        for (int t = 0; t < kHistory; ++t)
            std::copy(f.begin(), f.end(), history_.begin() + t * kPerFrame);
        history_filled_ = true;
    }
    else
    {
        std::copy(history_.begin() + kPerFrame, history_.end(), history_.begin());
        std::copy(f.begin(), f.end(), history_.end() - kPerFrame);
    }

    // ---- history, term-major (each term's 10 frames, oldest .. newest) ----
    static constexpr int kTermWidth[5] = {3, 3, kJoints, kJoints, kActions};
    int off = 0, src = 0;
    for (int term = 0; term < 5; ++term)
    {
        for (int t = 0; t < kHistory; ++t)
            for (int k = 0; k < kTermWidth[term]; ++k)
                obs_[off + t * kTermWidth[term] + k] = history_[t * kPerFrame + src + k];
        off += kHistory * kTermWidth[term];
        src += kTermWidth[term];
    }

    // ---- goal: command 620 then anchor orientation 60 (extract_actor_goal layout) ----
    float* goal_cmd = obs_.data() + kHistoryDim;
    float* goal_ori = goal_cmd + kGoalFrames * 2 * kJoints;
    for (int i = 0; i < kGoalFrames; ++i)
    {
        const int last = holding_ ? frame_ : frames_ - 1;
        const int fi = std::min(frame_ + i * kGoalStride, last);
        std::copy_n(&ref_->q[static_cast<size_t>(fi) * kJoints], kJoints, goal_cmd + i * 2 * kJoints);
        std::copy_n(&ref_->dq[static_cast<size_t>(fi) * kJoints], kJoints, goal_cmd + i * 2 * kJoints + kJoints);
        const Eigen::Matrix3f rel = rot.transpose() * yaw_offset_ * refRotation(&ref_->quat[static_cast<size_t>(fi) * 4]);
        float* o = goal_ori + i * 6;
        o[0] = rel(0, 0); o[1] = rel(0, 1); o[2] = rel(1, 0); o[3] = rel(1, 1); o[4] = rel(2, 0); o[5] = rel(2, 1);
    }
    for (float v : obs_)
        if (!std::isfinite(v))
            throw std::runtime_error("non-finite observation");

    if (const char* dump = std::getenv("SM_DUMP_OBS"); dump && frame_ < start_frame_ + 3)
        if (FILE* fp = std::fopen(dump, "ab"))
        {
            const float q4[4] = {quat.w(), quat.x(), quat.y(), quat.z()};
            const Eigen::Matrix<float, 3, 3, Eigen::RowMajor> yo = yaw_offset_;
            std::fwrite(&frame_, sizeof(int), 1, fp);
            std::fwrite(obs_.data(), sizeof(float), kObsDim, fp);
            std::fwrite(q4, sizeof(float), 4, fp);
            std::fwrite(yo.data(), sizeof(float), 9, fp);
            std::fclose(fp);
        }

    // ---- safety: orientation vs (heading-aligned) reference, and absolute tilt ----
    const Eigen::Matrix3f rel_now = rot.transpose() * yaw_offset_ * refRotation(&ref_->quat[static_cast<size_t>(frame_) * 4]);
    const float ori_err_deg = std::acos(std::clamp((rel_now.trace() - 1.0f) * 0.5f, -1.0f, 1.0f)) * 57.29578f;
    ++tick_;
    if (ref_safety_ && tick_ > ref_grace_ticks_)
    {
        const float proj_grav_z = -rel_now(2, 2);  // = -(err^-1 * z).z, -1 when aligned
        ref_fail_ = proj_grav_z > ref_grav_z_ ? ref_fail_ + 1 : 0;
        if (ref_fail_ >= ref_fail_frames_)
            throw std::runtime_error("reference deviation exceeded");
    }
    if (-rot(2, 2) > tilt_grav_z_)
        throw std::runtime_error(fmt::format("robot tilted beyond limit: gravity_z {:.3f} > {:.2f} (quat wxyz {:.3f} {:.3f} {:.3f} {:.3f})",
                                             -rot(2, 2), tilt_grav_z_, quat.w(), quat.x(), quat.y(), quat.z()));

    // ---- inference ----
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const int64_t obs_shape[2] = {1, kObsDim}, ts_shape[2] = {1, 1};
    float ts = static_cast<float>(frame_);
    std::array<Ort::Value, 2> inputs = {
        Ort::Value::CreateTensor<float>(mem, obs_.data(), kObsDim, obs_shape, 2),
        Ort::Value::CreateTensor<float>(mem, &ts, 1, ts_shape, 2)};
    const char* in_names[2] = {input_names_[0].c_str(), input_names_[1].c_str()};
    const char* out_name = output_names_[actions_output_].c_str();
    auto out = session_->Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 2, &out_name, 1);
    const float* act = out[0].GetTensorData<float>();
    for (int i = 0; i < kActions; ++i)
    {
        if (!std::isfinite(act[i]))
            throw std::runtime_error("non-finite action");
        last_action_[i] = std::clamp(act[i], -clip_actions_, clip_actions_);
    }

    // ---- joint targets: reference for every joint, policy joints overwritten by the action ----
    const float* ref_q = &ref_->q[static_cast<size_t>(frame_) * kJoints];
    std::array<float, kJoints> q_des{};
    for (int j = 0; j < kJoints; ++j)
        q_des[sdk_of_[j]] = ref_q[j];
    for (int i = 0; i < kActions; ++i)
        if (!direct_ref_[i])
        {
            const int j = action_joint_[i];
            q_des[sdk_of_[j]] = default_q_[j] + last_action_[i] * action_scale_[i];
        }
    const int played = frame_ - start_frame_;
    if (played < blend_ticks_)
    {
        const float a = smoothstep(static_cast<float>(played + 1) / blend_ticks_);
        for (int sdk = 0; sdk < kJoints; ++sdk)
            q_des[sdk] = q_enter_sdk_[sdk] + a * (q_des[sdk] - q_enter_sdk_[sdk]);
    }
    {
        std::lock_guard<std::mutex> lock(target_mtx_);
        q_target_sdk_ = q_des;
    }

    writeRecord(q_des, q_sdk, tau_sdk, ref_q, ori_err_deg, -rot(2, 2));
    if (played % 50 == 0)
    {
        float err = 0.0f;
        for (int j = 0; j < kJoints; ++j)
            err += std::abs(q_sdk[sdk_of_[j]] - ref_q[j]);
        spdlog::info("SuperMimic frame {} ({:.1f}s) joint_err {:.2f} deg ori_err {:.2f} deg", frame_, frame_ * step_dt_,
                     err / kJoints * 57.29578f, ori_err_deg);
    }
    if (holding_)
        return;  // keep tracking the last reference frame until the operator switches state
    if (++frame_ >= start_frame_ + play_frames_)
    {
        if (hold_at_end_)
        {
            frame_ = start_frame_ + play_frames_ - 1;
            holding_ = true;
            spdlog::info("SuperMimic finished at frame {}: holding the last frame (switch state to leave)", frame_);
        }
        else
        {
            spdlog::info("SuperMimic finished at frame {}", frame_ - 1);
            finished_ = true;
        }
    }
}

void State_SuperMimic::openRecord()
{
    if (record_dir_.empty())
        return;
    std::error_code ec;
    std::filesystem::create_directories(record_dir_, ec);
    char ts[32];
    const std::time_t now = std::time(nullptr);
    std::strftime(ts, sizeof(ts), "%Y%m%d_%H%M%S", std::localtime(&now));
    const auto path = (std::filesystem::path(record_dir_) / ("supermimic_" + std::string(ts) + ".csv")).string();
    record_fp_ = std::fopen(path.c_str(), "w");
    if (!record_fp_)
        return;
    std::fprintf(record_fp_, "frame,t,ori_err_deg,grav_z,odom_x,odom_y,odom_z,expect_x,expect_y");
    for (const char* tag : {"ref", "cmd", "q", "tau"})
        for (int sdk = 0; sdk < kJoints; ++sdk)
            std::fprintf(record_fp_, ",%s/%s", tag, kSdkNames[sdk]);
    std::fprintf(record_fp_, "\n");
    spdlog::info("SuperMimic: recording {}", path);
}

void State_SuperMimic::writeRecord(const std::array<float, kJoints>& q_cmd_sdk, const std::array<float, kJoints>& q_sdk,
                                   const std::array<float, kJoints>& tau_sdk, const float* ref, float ori_err_deg,
                                   float grav_z)
{
    if (!record_fp_)
        return;
    std::array<float, kJoints> ref_sdk{};
    for (int j = 0; j < kJoints; ++j)
        ref_sdk[sdk_of_[j]] = ref[j];
    std::fprintf(record_fp_, "%d,%.3f,%.3f,%.4f,0,0,0,0,0", frame_, frame_ * step_dt_, ori_err_deg, grav_z);
    for (float v : ref_sdk) std::fprintf(record_fp_, ",%.4f", v);
    for (float v : q_cmd_sdk) std::fprintf(record_fp_, ",%.4f", v);
    for (float v : q_sdk) std::fprintf(record_fp_, ",%.4f", v);
    for (float v : tau_sdk) std::fprintf(record_fp_, ",%.2f", v);
    std::fprintf(record_fp_, "\n");
}
