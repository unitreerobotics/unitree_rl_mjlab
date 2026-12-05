#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "State_SuperMimic.h"

#include <unitree/idl/go2/WirelessController_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include <atomic>
#include <chrono>

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

namespace
{
// Virtual remote keys (rt/virtual_remote_keys, WirelessController_.keys) OR-ed into the
// LowState wireless_remote button bits before the joystick is parsed. Used to drive the
// FSM from scripts in sim2sim. Keys expire 400 ms after the last message, so nothing
// changes unless somebody publishes on that topic.
std::atomic<uint16_t> g_virtual_keys{0};
std::atomic<int64_t> g_virtual_keys_ms{0};
unitree::robot::ChannelSubscriberPtr<unitree_go::msg::dds_::WirelessController_> g_virtual_sub;

int64_t now_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void enable_virtual_keys()
{
    g_virtual_sub = std::make_shared<
        unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::WirelessController_>>("rt/virtual_remote_keys");
    g_virtual_sub->InitChannel([](const void* msg) {
        const auto* m = static_cast<const unitree_go::msg::dds_::WirelessController_*>(msg);
        g_virtual_keys = m->keys();
        g_virtual_keys_ms = now_ms();
    });
    FSMState::pre_update_hook = []() {
        if (now_ms() - g_virtual_keys_ms.load() > 400)
            return;
        const uint16_t keys = g_virtual_keys.load();
        std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
        auto& wr = FSMState::lowstate->msg_.wireless_remote();
        wr[2] |= static_cast<uint8_t>(keys & 0xFF);
        wr[3] |= static_cast<uint8_t>(keys >> 8);
    };
}
}  // namespace

void init_fsm_state()
{
    auto lowcmd_sub = std::make_shared<unitree::robot::g1::subscription::LowCmd>();
    lowcmd_sub->set_timeout_ms(200);
    usleep(300000);
    if (!lowcmd_sub->isTimeout())
    {
        spdlog::warn("Another process is using the lowcmd channel; attempting to release onboard motion service...");
        unitree::robot::go2::shutdown();
        usleep(300000);
        if (!lowcmd_sub->isTimeout())
        {
            spdlog::critical("The other process is still using the lowcmd channel, please close it first.");
            exit(EXIT_FAILURE);
        }
    }
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for connection to robot...");
    FSMState::lowstate->wait_for_connection();
    spdlog::info("Connected to robot.");
}

int main(int argc, char** argv)
{
    auto vm = param::helper(argc, argv);

    std::cout << " --- Unitree Robotics --- \n";
    std::cout << "     H2X (25p9) SuperMimic Controller \n";

    unitree::robot::ChannelFactory::Instance()->Init(0, vm["network"].as<std::string>());

    init_fsm_state();
    const char* vk_env = std::getenv("H2X_VIRTUAL_KEYS");
    if ((vk_env && std::string(vk_env) == "1") ||
        (param::config["virtual_remote_keys"] && param::config["virtual_remote_keys"].as<bool>()))
    {
        enable_virtual_keys();
        spdlog::info("Virtual remote keys enabled on rt/virtual_remote_keys");
    }

    // Echo the machine mode reported by the robot and command joints in PR mode.
    {
        std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
        FSMState::lowcmd->msg_.mode_machine() = FSMState::lowstate->msg_.mode_machine();
    }
    FSMState::lowcmd->msg_.mode_pr() = 0;

    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
    fsm->start();

    std::cout << "[L2 + Up] FixStand,  then [R2 + A] SuperMimic,  [L2 + B] Passive at any time.\n";

    while (true)
    {
        sleep(1);
    }
    return 0;
}
