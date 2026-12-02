#include "p4/sim.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>
#include <sstream>
#include <thread>

namespace p4 {
namespace {
using namespace std::chrono;
namespace fs = std::filesystem;
std::ofstream writer(const fs::path &path) {
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path, std::ios::binary);
  out << std::setprecision(12);
  return out;
}
void save_config(const Scenario &c, const fs::path &path) {
  auto out = writer(path);
  out << std::setprecision(17)
      << "version=1\nvehicle=" << (c.aerial ? "aerial" : "ground")
      << "\nseed=" << c.seed << "\nduration_ms=" << c.duration / ms
      << "\nstep_ms=" << c.step / ms << "\ncamera_ms=" << c.camera / ms
      << "\nimu_ms=" << c.imu / ms << "\ncamera_delay_ms=" << c.delay / ms
      << "\njitter_ms=" << c.jitter / ms
      << "\nfault_start_ms=" << c.fault_start / ms
      << "\nfault_duration_ms=" << c.fault_duration / ms
      << "\nwidth=" << c.width << "\nheight=" << c.height
      << "\nfocal_px=" << c.focal << "\nradius_m=" << c.radius
      << "\nspeed_mps=" << c.speed << "\nslip=" << c.slip
      << "\nmotor_tau_s=" << c.motor_tau << "\nlight=" << c.light
      << "\nimage_noise=" << c.noise << "\nimu_noise=" << c.imu_noise
      << "\nroom_scale=" << c.room_scale
      << "\nmount_height_m=" << c.mount_height
      << "\ndynamic_object=" << int(c.dynamic_object) << "\n";
  out.close();
}
void write_image(const Image &im, const fs::path &rgb, const fs::path &depth) {
  auto color = writer(rgb);
  color << "P6\n" << im.width << ' ' << im.height << "\n255\n";
  color.write(reinterpret_cast<const char *>(im.rgb.data()), im.rgb.size());
  color.close();
  std::vector<uint8_t> big(im.depth.size() * 2);
  for (size_t i = 0; i < im.depth.size(); ++i) {
    big[2 * i] = im.depth[i] >> 8;
    big[2 * i + 1] = im.depth[i] & 255;
  }
  auto range = writer(depth);
  range << "P5\n" << im.width << ' ' << im.height << "\n65535\n";
  range.write(reinterpret_cast<const char *>(big.data()), big.size());
  range.close();
}
std::string image_stem(uint64_t index) {
  std::ostringstream name;
  name << "images/" << std::setw(7) << std::setfill('0') << index;
  return name.str();
}
enum class Kind {
  Physics,
  FaultOn,
  FaultOff,
  Camera,
  Imu,
  CameraDelivery,
  ImuDelivery,
  Control
};
struct Event {
  Time t;
  Kind kind;
  Time origin = 0;
  auto operator<=>(const Event &) const = default;
};
} // namespace
void run(const Scenario &c, const fs::path &output, const std::string &mode,
         DevicePort *port) {
  c.validate();
  if (mode != "offline" && mode != "realtime" && mode != "step")
    throw std::runtime_error("unknown execution mode");
  if (!output.parent_path().empty())
    fs::create_directories(output.parent_path());
  if (!fs::create_directory(output))
    throw std::runtime_error("run destination already exists: " +
                             output.string());
  auto marker = output / "INCOMPLETE";
  writer(marker) << "recording\n";
  save_config(c, output / "scenario.cfg");
  auto obs = output / "observations";
  fs::create_directories(obs / "images");
  fs::create_directories(output / "reference");
  auto calibration = writer(obs / "calibration.json");
  calibration << "{\"width\":" << c.width << ",\"height\":" << c.height
              << ",\"fx\":" << c.focal << ",\"fy\":" << c.focal
              << ",\"cx\":" << (c.width - 1) * 0.5
              << ",\"cy\":" << (c.height - 1) * 0.5
              << ",\"depth_scale\":1000,\"distortion\":[0,0,0,0,0],\"model\":"
                 "\"pinhole\"}\n";
  calibration.close();
  auto frames = writer(obs / "frames.csv"), imu = writer(obs / "imu.csv");
  auto truth = writer(output / "reference" / "trajectory.csv"),
       events = writer(output / "events.csv");
  auto commands = writer(output / "drive.csv");
  commands << std::setprecision(17) << "capture_ns,linear_mps,angular_rps\n";
  frames << "capture_ns,delivery_ns,rgb,depth\n";
  imu << "capture_ns,delivery_ns,ax,ay,az,gx,gy,gz\n";
  truth << "capture_ns,tx,ty,tz,qx,qy,qz,qw\n";
  events << "capture_ns,kind,detail\n";

  Physics p(c);
  auto scene = room(c);
  if (c.dynamic_object)
    scene.push_back(moving_box(0, c));
  std::priority_queue<Event, std::vector<Event>, std::greater<>> pending;
  pending.push({0, Kind::Camera});
  pending.push({0, Kind::Imu});
  pending.push({c.step, Kind::Physics});
  pending.push({0, Kind::Control});
  if (c.fault_duration && c.fault_start <= c.duration) {
    pending.push({c.fault_start, Kind::FaultOn});
    if (c.fault_start + c.fault_duration <= c.duration)
      pending.push({c.fault_start + c.fault_duration, Kind::FaultOff});
  }
  auto reschedule = [&](Event e, Time period) {
    if (e.t + period <= c.duration)
      pending.push({e.t + period, e.kind});
  };
  bool blackout = false, stepping = mode == "step", cancelled = false;
  Time grant = -1;
  std::array<double, 6> bias{};
  std::map<Time, Imu> inflight;
  Drive drive;
  Flight flight;
  auto start = steady_clock::now();
  events << "0,lifecycle,initialized\n";
  while (!pending.empty()) {
    Event e = pending.top();
    pending.pop();
    if (stepping && e.t > grant) {
      std::cout << "paused at " << e.t
                << " ns; enter=one physics interval, run=resume, quit=stop\n"
                << std::flush;
      std::string command;
      if (!std::getline(std::cin, command) || command == "quit") {
        cancelled = true;
        break;
      }
      if (command == "run")
        stepping = false;
      else if (!command.empty() && command != "step")
        throw std::runtime_error("expected step, run, or quit");
      grant = (e.t / c.step) * c.step + c.step - 1;
    }
    if (mode == "realtime")
      std::this_thread::sleep_until(start + nanoseconds(e.t));
    auto time_s = e.t * 1e-9;
    switch (e.kind) {
    case Kind::Physics: {
      p.step(drive, flight, c.step * 1e-9, time_s);
      reschedule(e, c.step);
      break;
    }
    case Kind::FaultOn:
    case Kind::FaultOff:
      blackout = e.kind == Kind::FaultOn;
      events << e.t << ",camera_fault," << (blackout ? "begin" : "end") << '\n';
      break;
    case Kind::Camera: {
      auto pose = p.camera();
      btQuaternion rotation;
      pose.optical_to_world.getRotation(rotation);
      rotation.normalize();
      truth << e.t << ',' << pose.origin.x() << ',' << pose.origin.y() << ','
            << pose.origin.z() << ',' << rotation.x() << ',' << rotation.y()
            << ',' << rotation.z() << ',' << rotation.w() << '\n';
      auto idx = uint64_t(e.t / c.camera);
      if (blackout) {
        frames << e.t << ',' << e.t << ",,\n";
        events << e.t << ",camera_missing,unavailable\n";
        if (port)
          port->camera_unavailable(e.t);
      } else {
        if (c.dynamic_object)
          scene.back() = moving_box(time_s, c);
        auto frame = render(c, scene, pose, idx);
        auto stem = image_stem(idx);
        auto rgb = stem + ".ppm", depth = stem + ".pgm";
        write_image(frame, obs / rgb, obs / depth);
        Time lag = std::max<Time>(
            0,
            c.delay + std::llround(noise_sample(c.seed, idx, 50) * c.jitter));
        frames << e.t << ',' << e.t + lag << ',' << rgb << ',' << depth << '\n';
        events << e.t << ",camera_capture," << idx << '\n';
        pending.push({e.t + lag, Kind::CameraDelivery, e.t});
      }
      reschedule(e, c.camera);
      break;
    }
    case Kind::Imu: {
      auto measured = p.ideal_imu();
      auto idx = uint64_t(e.t / c.imu);
      Time delivery = e.t + ms;
      imu << e.t << ',' << delivery;
      for (unsigned j = 0; j < 6; ++j) {
        double scale = c.imu_noise * (j < 3 ? 1.0 : 0.1);
        bias[j] += scale * 0.015 * std::sqrt(c.imu * 1e-9) *
                   noise_sample(c.seed, idx, 10 + j);
        auto &value = j < 3 ? measured.accel[j] : measured.gyro[j - 3];
        value +=
            btScalar(bias[j] + scale * (0.2 * noise_sample(c.seed, 0, 30 + j) +
                                        noise_sample(c.seed, idx, j)));
        imu << ',' << value;
      }
      imu << '\n';
      events << e.t << ",imu_capture," << idx << '\n';
      if (port)
        inflight.emplace(e.t, measured);
      pending.push({delivery, Kind::ImuDelivery, e.t});
      reschedule(e, c.imu);
      break;
    }
    case Kind::CameraDelivery: {
      events << e.t << ",camera_delivery," << e.origin << '\n';
      auto stem = image_stem(e.origin / c.camera);
      if (port)
        port->camera_delivered(e.origin, e.t, obs / (stem + ".ppm"),
                               obs / (stem + ".pgm"));
      break;
    }
    case Kind::ImuDelivery:
      events << e.t << ",imu_delivery," << e.origin << '\n';
      if (port) {
        port->imu_delivered(e.origin, e.t, inflight.at(e.origin));
        inflight.erase(e.origin);
      }
      break;
    case Kind::Control: {
      if (e.t >= c.duration)
        break;
      if (c.aerial)
        flight = reference_flight(p, time_s);
      else {
        auto external = port ? port->command(e.t) : std::nullopt;
        drive = external.value_or(reference_drive(c, time_s));
        commands << e.t << ',' << drive.linear << ',' << drive.angular << '\n';
      }
      reschedule(e, c.step);
      break;
    }
    }
  }
  frames.close();
  imu.close();
  truth.close();
  events.close();
  commands.close();
  if (cancelled) {
    writer(marker) << "cancelled by operator\n";
    return;
  }
  fs::remove(marker);
}

void benchmark(const Scenario &c, int repetitions) {
  if (repetitions < 1 || repetitions > 10000)
    throw std::invalid_argument("repetitions outside [1,10000]");
  Physics p(c);
  auto scene = room(c);
  std::cout << "repetition,tiled,frames,pixels,elapsed_ms,checksum\n";
  for (int r = 0; r < repetitions; ++r)
    for (int pass = 0; pass < 2; ++pass) {
      bool optimized = (pass + r) % 2;
      uint64_t sum = 0;
      auto start = steady_clock::now();
      for (int i = 0; i < 8; ++i) {
        auto pose = p.camera();
        auto yaw =
            btMatrix3x3(btQuaternion(btVector3(0, 0, 1), btScalar(i * 0.23)));
        pose.optical_to_world = yaw * pose.optical_to_world;
        auto image = render(c, scene, pose, i, optimized);
        for (auto b : image.rgb)
          sum = sum * 33 + b;
        for (auto d : image.depth)
          sum = sum * 33 + d;
      }
      auto elapsed =
          duration<double, std::milli>(steady_clock::now() - start).count();
      std::cout << r << ',' << optimized << ",8," << 8 * c.width * c.height
                << ',' << elapsed << ',' << sum << '\n';
    }
}
} // namespace p4
