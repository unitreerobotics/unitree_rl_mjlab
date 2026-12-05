// Copyright 2021 DeepMind Technologies Limited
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

#include "glfw_adapter.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <mujoco/mujoco.h>
#include "simulate.h"
#include "array_safety.h"
#include "unitree_sdk2_bridge.h"
#include "param.h"

#define MUJOCO_PLUGIN_DIR "mujoco_plugin"
#define NUM_MOTOR_IDL_GO 20

extern "C"
{
#if defined(_WIN32) || defined(__CYGWIN__)
#include <windows.h>
#else
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <sys/errno.h>
#include <unistd.h>
#endif
}

class ElasticBand
{
public:
  ElasticBand(){};
  void Advance(const std::vector<double> &x, const std::vector<double> &dx)
  {
    std::vector<double> delta_x = {0.0, 0.0, 0.0};
    delta_x[0] = point_[0] - x[0];
    delta_x[1] = point_[1] - x[1];
    delta_x[2] = point_[2] - x[2];
    double distance = std::sqrt(delta_x[0] * delta_x[0] + delta_x[1] * delta_x[1] + delta_x[2] * delta_x[2]);
    if (distance <= 1e-6)
    {
      f_ = {0.0, 0.0, 0.0};
      return;
    }

    std::vector<double> direction = {0.0, 0.0, 0.0};
    direction[0] = delta_x[0] / distance;
    direction[1] = delta_x[1] / distance;
    direction[2] = delta_x[2] / distance;

    double v = dx[0] * direction[0] + dx[1] * direction[1] + dx[2] * direction[2];
    double target_length = length_.load();

    f_[0] = (stiffness_ * (distance - target_length) - damping_ * v) * direction[0];
    f_[1] = (stiffness_ * (distance - target_length) - damping_ * v) * direction[1];
    f_[2] = (stiffness_ * (distance - target_length) - damping_ * v) * direction[2];
  }


  double stiffness_ = 200;
  double damping_ = 100;
  std::vector<double> point_ = {0, 0, 3};
  std::atomic<double> length_{0.0};
  std::atomic<bool> enable_{true};
  std::vector<double> f_ = {0, 0, 0};
};
inline ElasticBand elastic_band;


namespace
{
  namespace mj = ::mujoco;
  namespace mju = ::mujoco::sample_util;

  // constants
  const double syncMisalign = 0.1;       // maximum mis-alignment before re-sync (simulation seconds)
  const double simRefreshFraction = 0.7; // fraction of refresh available for simulation
  const int kErrorLength = 1024;         // load error string length

  // model and data
  mjModel *m = nullptr;
  mjData *d = nullptr;
  std::atomic<bool> model_ready{false};
  std::mutex bridge_mtx;
  UnitreeSDK2BridgeBase *g_bridge = nullptr;
  mj::Simulate *g_sim = nullptr;
  GLFWkeyfun prev_key_cb = nullptr;

  void UpdateBandAttachedLink(const mjModel *model)
  {
    int body_id = mj_name2id(model, mjOBJ_BODY, "torso_link");
    if (body_id < 0)
    {
      body_id = mj_name2id(model, mjOBJ_BODY, "base_link");
    }
    param::config.band_attached_link.store(body_id >= 0 ? 6 * body_id : -1);
  }

  // Update before every physics step, including steps taken after re-sync.
  void ApplyElasticBand(mjData *data)
  {
    if (param::config.enable_elastic_band == 1)
    {
      int attached = param::config.band_attached_link.load();
      if (attached < 0)
      {
        return;
      }
      auto *force = data->xfrc_applied + attached;
      if (elastic_band.enable_.load())
      {
        std::vector<double> x = {data->qpos[0], data->qpos[1], data->qpos[2]};
        std::vector<double> dx = {data->qvel[0], data->qvel[1], data->qvel[2]};
        elastic_band.Advance(x, dx);
        std::copy(elastic_band.f_.begin(), elastic_band.f_.end(), force);
      }
      else
      {
        mju_zero(force, 3);
      }
    }
  }

  // control noise variables
  mjtNum *ctrlnoise = nullptr;

  using Seconds = std::chrono::duration<double>;

  //---------------------------------------- plugin handling -----------------------------------------

  // return the path to the directory containing the current executable
  // used to determine the location of auto-loaded plugin libraries
  std::string getExecutableDir()
  {
#if defined(_WIN32) || defined(__CYGWIN__)
    constexpr char kPathSep = '\\';
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      DWORD buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        DWORD written = GetModuleFileNameA(nullptr, realpath.get(), buf_size);
        if (written < buf_size)
        {
          success = true;
        }
        else if (written == buf_size)
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
        else
        {
          std::cerr << "failed to retrieve executable path: " << GetLastError() << "\n";
          return "";
        }
      }
      return realpath.get();
    }();
#else
    constexpr char kPathSep = '/';
#if defined(__APPLE__)
    std::unique_ptr<char[]> buf(nullptr);
    {
      std::uint32_t buf_size = 0;
      _NSGetExecutablePath(nullptr, &buf_size);
      buf.reset(new char[buf_size]);
      if (!buf)
      {
        std::cerr << "cannot allocate memory to store executable path\n";
        return "";
      }
      if (_NSGetExecutablePath(buf.get(), &buf_size))
      {
        std::cerr << "unexpected error from _NSGetExecutablePath\n";
      }
    }
    const char *path = buf.get();
#else
    const char *path = "/proc/self/exe";
#endif
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      std::uint32_t buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        ssize_t written = readlink(path, realpath.get(), buf_size);
        if (written < 0)
        {
          if (errno == EINVAL)
          {
            // path is already not a symlink, just use it
            return path;
          }

          std::cerr << "error while resolving executable path: " << strerror(errno) << '\n';
          return "";
        }
        else if (static_cast<std::uint32_t>(written) < buf_size)
        {
          realpath.get()[written] = '\0';
          success = true;
        }
        else
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
      }
      return realpath.get();
    }();
#endif

    if (realpath.empty())
    {
      return "";
    }

    for (std::size_t i = realpath.size() - 1; i > 0; --i)
    {
      if (realpath.c_str()[i] == kPathSep)
      {
        return realpath.substr(0, i);
      }
    }

    // don't scan through the entire file system's root
    return "";
  }

  // scan for libraries in the plugin directory to load additional plugins
  void scanPluginLibraries()
  {
    // check and print plugins that are linked directly into the executable
    int nplugin = mjp_pluginCount();
    if (nplugin)
    {
      std::printf("Built-in plugins:\n");
      for (int i = 0; i < nplugin; ++i)
      {
        std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
      }
    }

    // define platform-specific strings
#if defined(_WIN32) || defined(__CYGWIN__)
    const std::string sep = "\\";
#else
    const std::string sep = "/";
#endif

    // try to open the ${EXECDIR}/plugin directory
    // ${EXECDIR} is the directory containing the simulate binary itself
    const std::string executable_dir = getExecutableDir();
    if (executable_dir.empty())
    {
      return;
    }

    const std::string plugin_dir = getExecutableDir() + sep + MUJOCO_PLUGIN_DIR;
    mj_loadAllPluginLibraries(
        plugin_dir.c_str(), +[](const char *filename, int first, int count)
                            {
        std::printf("Plugins registered by library '%s':\n", filename);
        for (int i = first; i < first + count; ++i) {
          std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
        } });
  }

  //------------------------------------------- simulation -------------------------------------------

  mjModel *LoadModel(const char *file, mj::Simulate &sim)
  {
    // this copy is needed so that the mju::strlen call below compiles
    char filename[mj::Simulate::kMaxFilenameLength];
    mju::strcpy_arr(filename, file);

    // make sure filename is not empty
    if (!filename[0])
    {
      return nullptr;
    }

    // load and compile
    char loadError[kErrorLength] = "";
    mjModel *mnew = 0;
    if (mju::strlen_arr(filename) > 4 &&
        !std::strncmp(filename + mju::strlen_arr(filename) - 4, ".mjb",
                      mju::sizeof_arr(filename) - mju::strlen_arr(filename) + 4))
    {
      mnew = mj_loadModel(filename, nullptr);
      if (!mnew)
      {
        mju::strcpy_arr(loadError, "could not load binary model");
      }
    }
    else
    {
      mnew = mj_loadXML(filename, nullptr, loadError, kErrorLength);
      // remove trailing newline character from loadError
      if (loadError[0])
      {
        int error_length = mju::strlen_arr(loadError);
        if (loadError[error_length - 1] == '\n')
        {
          loadError[error_length - 1] = '\0';
        }
      }
    }

    mju::strcpy_arr(sim.load_error, loadError);

    if (!mnew)
    {
      std::printf("%s\n", loadError);
      return nullptr;
    }

    // compiler warning: print and pause
    if (loadError[0])
    {
      // mj_forward() below will print the warning message
      std::printf("Model compiled, but simulation warning (paused):\n  %s\n", loadError);
      sim.run = 0;
    }

    return mnew;
  }

  // simulate in background thread (while rendering in main thread)
  void PhysicsLoop(mj::Simulate &sim)
  {
    // cpu-sim syncronization point
    std::chrono::time_point<mj::Simulate::Clock> syncCPU;
    mjtNum syncSim = 0;

    // ChannelFactory::Instance()->Init(0);
    // UnitreeDds ud(d);

    // run until asked to exit
    auto applyLoadedModel = [&](mjModel *mnew, const char *filename)
    {
      mjData *dnew = mnew ? mj_makeData(mnew) : nullptr;
      if (!dnew)
      {
        if (mnew)
        {
          mj_deleteModel(mnew);
        }
        sim.LoadMessageClear();
        return;
      }

      // Simulate::Load waits for the render thread, which needs sim.mtx: call it
      // before taking the lock.
      sim.Load(mnew, dnew, filename);
      const std::unique_lock<std::recursive_mutex> lock(sim.mtx);

      mj_deleteData(d);
      mj_deleteModel(m);

      m = mnew;
      d = dnew;
      mj_forward(m, d);
      UpdateBandAttachedLink(m);
      {
        std::lock_guard<std::mutex> bridge_lock(bridge_mtx);
        if (g_bridge)
        {
          g_bridge->setModelData(m, d);
        }
      }
      model_ready.store(true);

      free(ctrlnoise);
      ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
      mju_zero(ctrlnoise, m->nu);
    };

    while (!sim.exitrequest.load())
    {
      if (sim.droploadrequest.load())
      {
        sim.LoadMessage(sim.dropfilename);
        mjModel *mnew = LoadModel(sim.dropfilename, sim);
        sim.droploadrequest.store(false);
        applyLoadedModel(mnew, sim.dropfilename);
      }

      if (sim.uiloadrequest.load())
      {
        sim.uiloadrequest.fetch_sub(1);
        sim.LoadMessage(sim.filename);
        mjModel *mnew = LoadModel(sim.filename, sim);
        applyLoadedModel(mnew, sim.filename);
      }

      // sleep for 1 ms or yield, to let main thread run
      //  yield results in busy wait - which has better timing but kills battery life
      if (sim.run && sim.busywait)
      {
        std::this_thread::yield();
      }
      else
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      // start_paused: 2 -> stay paused until the controller commands joint stiffness
      if (param::config.start_paused == 2 && !sim.run)
      {
        std::lock_guard<std::mutex> bridge_lock(bridge_mtx);
        static bool started = false;
        if (!started && g_bridge && g_bridge->controller_engaged_.load())
        {
          started = true;
          sim.run = 1;
          std::printf("controller engaged (lowcmd kp > 0): physics running\n");
        }
      }

      {
        // lock the sim mutex
        const std::unique_lock<std::recursive_mutex> lock(sim.mtx);

        // run only if model is present
        if (m)
        {
          // running
          if (sim.run)
          {
            bool stepped = false;

            // record cpu time at start of iteration
            const auto startCPU = mj::Simulate::Clock::now();

            // elapsed CPU and simulation time since last sync
            const auto elapsedCPU = startCPU - syncCPU;
            double elapsedSim = d->time - syncSim;

            // inject noise
            if (sim.ctrl_noise_std)
            {
              // convert rate and scale to discrete time (Ornstein–Uhlenbeck)
              mjtNum rate = mju_exp(-m->opt.timestep / mju_max(sim.ctrl_noise_rate, mjMINVAL));
              mjtNum scale = sim.ctrl_noise_std * mju_sqrt(1 - rate * rate);

              for (int i = 0; i < m->nu; i++)
              {
                // update noise
                ctrlnoise[i] = rate * ctrlnoise[i] + scale * mju_standardNormal(nullptr);

                // apply noise
                d->ctrl[i] = ctrlnoise[i];
              }
            }

            // requested slow-down factor
            double slowdown = 100 / sim.percentRealTime[sim.real_time_index];

            // misalignment condition: distance from target sim time is bigger than syncmisalign
            bool misaligned =
                mju_abs(Seconds(elapsedCPU).count() / slowdown - elapsedSim) > syncMisalign;

            // out-of-sync (for any reason): reset sync times, step
            if (elapsedSim < 0 || elapsedCPU.count() < 0 || syncCPU.time_since_epoch().count() == 0 ||
                misaligned || sim.speed_changed)
            {
              // re-sync
              syncCPU = startCPU;
              syncSim = d->time;
              sim.speed_changed = false;

              // run single step, let next iteration deal with timing
              ApplyElasticBand(d);
              mj_step(m, d);
              stepped = true;
            }

            // in-sync: step until ahead of cpu
            else
            {
              bool measured = false;
              mjtNum prevSim = d->time;

              double refreshTime = simRefreshFraction / sim.refresh_rate;

              // step while sim lags behind cpu and within refreshTime
              while (Seconds((d->time - syncSim) * slowdown) < mj::Simulate::Clock::now() - syncCPU &&
                     mj::Simulate::Clock::now() - startCPU < Seconds(refreshTime))
              {
                // measure slowdown before first step
                if (!measured && elapsedSim)
                {
                  sim.measured_slowdown =
                      std::chrono::duration<double>(elapsedCPU).count() / elapsedSim;
                  measured = true;
                }

                // call mj_step
                ApplyElasticBand(d);
                mj_step(m, d);
                stepped = true;

                // break if reset
                if (d->time < prevSim)
                {
                  break;
                }
              }
            }

            // save current state to history buffer
            if (stepped)
            {
              sim.AddToHistory();
            }
          }

          // paused
          else
          {
            // run mj_forward, to update rendering and joint sliders
            mj_forward(m, d);
            sim.speed_changed = true;
          }
        }
      } // release std::lock_guard<std::mutex>
    }
  }
} // namespace

//-------------------------------------- physics_thread --------------------------------------------

void PhysicsThread(mj::Simulate *sim, const char *filename)
{
  // request loadmodel if file given (otherwise drag-and-drop)
  if (filename != nullptr)
  {
    sim->LoadMessage(filename);
    mjModel *mnew = LoadModel(filename, *sim);
    mjData *dnew = nullptr;
    if (mnew)
      dnew = mj_makeData(mnew);
    if (dnew)
    {
      // Simulate::Load waits for the render thread, which needs sim->mtx: call it
      // before taking the lock.
      sim->Load(mnew, dnew, filename);
      const std::unique_lock<std::recursive_mutex> lock(sim->mtx);
      m = mnew;
      d = dnew;
      mj_forward(m, d);
      UpdateBandAttachedLink(m);

      // allocate ctrlnoise
      free(ctrlnoise);
      ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
      mju_zero(ctrlnoise, m->nu);
      model_ready.store(true);
    }
    else
    {
      if (mnew)
        mj_deleteModel(mnew);
      sim->LoadMessageClear();
    }
  }

  PhysicsLoop(*sim);
}

void UnitreeSdk2BridgeThread(mj::Simulate *sim)
{
  // Wait for mujoco data
  while (!sim->exitrequest.load())
  {
    if (model_ready.load())
    {
      std::cout << "Mujoco data is prepared" << std::endl;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  if (sim->exitrequest.load())
  {
    return;
  }

  unitree::robot::ChannelFactory::Instance()->Init(param::config.domain_id, param::config.interface);

  std::unique_ptr<UnitreeSDK2BridgeBase> interface = nullptr;
  {
    const std::unique_lock<std::recursive_mutex> lock(sim->mtx);
    if (m->nu > NUM_MOTOR_IDL_GO)
    {
      interface = std::make_unique<G1Bridge>(m, d, &sim->mtx);
    }
    else
    {
      interface = std::make_unique<Go2Bridge>(m, d, &sim->mtx);
    }
  }

  {
    std::lock_guard<std::mutex> bridge_lock(bridge_mtx);
    g_bridge = interface.get();
  }
  interface->start();

  while (!sim->exitrequest.load())
  {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  {
    std::lock_guard<std::mutex> bridge_lock(bridge_mtx);
    g_bridge = nullptr;
  }
  interface->stop();
}
//------------------------------------------ main --------------------------------------------------

// machinery for replacing command line error by a macOS dialog box when running under Rosetta
#if defined(__APPLE__) && defined(__AVX__)
extern void DisplayErrorDialogBox(const char *title, const char *msg);
static const char *rosetta_error_msg = nullptr;
__attribute__((used, visibility("default"))) extern "C" void _mj_rosettaError(const char *msg)
{
  rosetta_error_msg = msg;
}
#endif

// user keyboard callback
void user_key_cb(GLFWwindow *window, int key, int scancode, int act, int mods)
{
  bool handled = false;
  if (act == GLFW_PRESS)
  {
    if (param::config.enable_elastic_band == 1)
    {
      if (key == GLFW_KEY_9)
      {
        elastic_band.enable_.store(!elastic_band.enable_.load());
        handled = true;
      }
      else if (key == GLFW_KEY_7 || key == GLFW_KEY_UP)
      {
        elastic_band.length_.store(std::max(0.0, elastic_band.length_.load() - 0.1));
        handled = true;
      }
      else if (key == GLFW_KEY_8 || key == GLFW_KEY_DOWN)
      {
        elastic_band.length_.store(elastic_band.length_.load() + 0.1);
        handled = true;
      }
    }
    if (key == GLFW_KEY_BACKSPACE)
    {
      const std::unique_lock<std::recursive_mutex> lock(g_sim->mtx);
      if (m)
      {
        mj_resetData(m, d);
        mj_forward(m, d);
      }
      handled = true;
    }
  }
  if (!handled && prev_key_cb)
  {
    prev_key_cb(window, key, scancode, act, mods);
  }
}

// run event loop
int main(int argc, char **argv)
{

  // display an error if running on macOS under Rosetta 2
#if defined(__APPLE__) && defined(__AVX__)
  if (rosetta_error_msg)
  {
    DisplayErrorDialogBox("Rosetta 2 is not supported", rosetta_error_msg);
    std::exit(1);
  }
#endif

  // print version, check compatibility
  std::printf("MuJoCo version %s\n", mj_versionString());
  if (mjVERSION_HEADER != mj_version())
  {
    mju_error("Headers and library have different versions");
  }

  // scan for libraries in the plugin directory to load additional plugins
  scanPluginLibraries();

  mjvCamera cam;
  mjv_defaultCamera(&cam);

  mjvOption opt;
  mjv_defaultOption(&opt);

  mjvPerturb pert;
  mjv_defaultPerturb(&pert);

  // Load simulation configuration
  std::filesystem::path proj_dir = std::filesystem::path(getExecutableDir()).parent_path();
  param::config.load_from_yaml(proj_dir / "config.yaml");
  param::helper(argc, argv);
  if (param::config.robot_scene.is_relative())
  {
    param::config.robot_scene = proj_dir.parent_path() / param::config.robot_scene;
  }

  // simulate object encapsulates the UI
  auto sim = std::make_unique<mj::Simulate>(
    std::make_unique<mj::GlfwAdapter>(),
    &cam, &opt, &pert, /* is_passive = */ false);
  g_sim = sim.get();
  if (param::config.start_paused >= 1)
    sim->run = 0;  // 1: press Space to run; 2: run once the controller commands stiffness (lowcmd kp > 0)

  std::thread unitree_thread(UnitreeSdk2BridgeThread, sim.get());

  // start physics thread
  std::thread physicsthreadhandle(&PhysicsThread, sim.get(), param::config.robot_scene.c_str());
  // start simulation UI loop (blocking call)
  prev_key_cb = glfwSetKeyCallback(static_cast<mj::GlfwAdapter*>(sim->platform_ui.get())->window(), user_key_cb);
  sim->RenderLoop();

  // ensure background threads stop cleanly before deleting MuJoCo model/data
  sim->exitrequest.store(1);
  if (unitree_thread.joinable())
  {
    unitree_thread.join();
  }
  if (physicsthreadhandle.joinable())
  {
    physicsthreadhandle.join();
  }

  free(ctrlnoise);
  ctrlnoise = nullptr;
  mj_deleteData(d);
  d = nullptr;
  mj_deleteModel(m);
  m = nullptr;
  g_sim = nullptr;

  return 0;
}
