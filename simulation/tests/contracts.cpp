#include "p4/sim.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace p4;
namespace {
void require(bool pass, const char *what) {
  if (!pass)
    throw std::runtime_error(what);
}
void test_native_inputs() {
  auto rejects = [](auto action) {
    try {
      action();
    } catch (const std::runtime_error &) {
      return true;
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  Scenario c;
  c.jitter = -1;
  require(rejects([&] { c.validate(); }), "negative jitter");
  c.jitter = ms + 1;
  require(rejects([&] { c.validate(); }), "sub-millisecond replay truncation");
  c.jitter = std::numeric_limits<Time>::max();
  require(rejects([&] { c.validate(); }), "time overflow");
  c.jitter = 0;
  c.focal = std::numeric_limits<double>::quiet_NaN();
  require(rejects([&] { Physics bad(c); }), "nonfinite native configuration");
  Physics physics(Scenario{});
  require(rejects([&] { physics.step({}, {}, 0.01, c.focal); }),
          "nonfinite obstacle time");
}
double displacement(double dt, double slip = 0) {
  Scenario c;
  c.slip = slip;
  Physics p(c);
  for (int i = 0; i < int(std::lround(1 / dt)); ++i)
    p.step({0.5, 0}, {}, dt, (i + 1) * dt);
  return p.body().getOrigin().x();
}
class ReactiveDriver final : public DevicePort {
public:
  int images = 0, imu_samples = 0, outages = 0;
  Time last_delivery = -1;
  void observe(Time capture, Time delivery) {
    require(delivery >= capture && delivery >= last_delivery,
            "sensor delivery ordering");
    last_delivery = delivery;
  }
  void camera_delivered(Time capture, Time delivery,
                        const std::filesystem::path &color,
                        const std::filesystem::path &depth) override {
    observe(capture, delivery);
    require(std::filesystem::file_size(color) > 20 &&
                std::filesystem::file_size(depth) > 20,
            "unavailable delivery payload");
    ++images;
  }
  void imu_delivered(Time capture, Time delivery, Imu value) override {
    observe(capture, delivery);
    require(std::isfinite(value.accel.length2()), "invalid measured IMU");
    ++imu_samples;
  }
  void camera_unavailable(Time) override { ++outages; }
  std::optional<Drive> command(Time t) override {
    require(t >= last_delivery, "command observed a future delivery");
    return Drive{images ? 0.3 : 0.0, 0};
  }
};
void test_device_port() {
  namespace fs = std::filesystem;
  Scenario c;
  c.width = 32;
  c.height = 24;
  c.duration = 80 * ms;
  c.camera = 20 * ms;
  c.fault_start = 40 * ms;
  c.fault_duration = 20 * ms;
  c.delay = 15 * ms;
  c.jitter = 0;
  auto instance = std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count());
  auto output = fs::temp_directory_path() / ("p4-sil-contract-" + instance);
  ReactiveDriver driver;
  run(c, output, "offline", &driver);
  require(driver.images == 4 && driver.imu_samples == 9 && driver.outages == 1,
          "SIL sensor counts");
  std::ifstream commands(output / "drive.csv");
  std::string line;
  for (int row = 0; row < 3; ++row)
    std::getline(commands, line);
  require(line == "10000000,0,0", "command moved before first camera delivery");
  std::getline(commands, line);
  require(line.starts_with("20000000,") &&
              std::abs(std::stod(line.substr(line.find(',') + 1)) - 0.3) <
                  1e-12,
          "command missed delivered camera");
  fs::remove_all(output);
}
} // namespace
int main() {
  try {
    test_native_inputs();
    double expected = 0.5 * (1 - 0.08 * (1 - std::exp(-1 / 0.08)));
    auto coarse = displacement(0.02), fine = displacement(0.005);
    require(std::abs(fine - expected) < 0.002 &&
                std::abs(fine - expected) < std::abs(coarse - expected),
            "actuator transient or step convergence");
    require(std::abs(displacement(0.005, 0.3) / fine - 0.7) < 0.001,
            "wheel slip response");
    Scenario c;
    c.dynamic_object = false;
    Physics ground(c);
    for (int i = 0; i < 100; ++i)
      ground.step({0, 1}, {}, 0.01, i * 0.01);
    const auto f = ground.body().getBasis().getColumn(0);
    require(std::abs(std::atan2(f.y(), f.x()) - 0.925) < 0.004,
            "differential angular motion");
    Physics colliding(c);
    for (int i = 0; i < 1200; ++i)
      colliding.step({1, 0}, {}, 0.01, i * 0.01);
    require(colliding.body().getOrigin().x() < 3.8 &&
                colliding.body().getOrigin().x() > 2.0,
            "Bullet obstacle contact");
    Physics stationary(c);
    auto start = stationary.camera();
    require(std::abs(start.origin.z() - c.mount_height) < 1e-5 &&
                start.optical_to_world.getColumn(2).x() > 0.99,
            "camera mount axes");
    require(std::abs(stationary.ideal_imu().accel.z() - 9.80665) < 1e-5,
            "stationary specific force");
    // A fronto-parallel plane at x=2 yields axial depth of 2 metres at all
    // pixels.
    Scene slab{{{2, -8, -8}, {2.1, 8, 8}, 1}};
    c.width = 64;
    c.height = 48;
    c.focal = 40;
    auto plane = render(c, slab, start, 0);
    for (auto z : plane.depth)
      require(z == 2000, "pinhole depth");
    auto scene = room(c);
    for (int i = 0; i < 8; ++i) {
      auto rotated = start;
      rotated.optical_to_world = btMatrix3x3(btQuaternion({0, 0, 1}, i * 0.8)) *
                                 start.optical_to_world;
      auto slow = render(c, scene, rotated, i, false),
           fast = render(c, scene, rotated, i, true);
      require(slow.rgb == fast.rgb && slow.depth == fast.depth,
              "tile culling changed observation");
    }
    c.aerial = true;
    Physics aerial(c);
    for (int i = 0; i < 400; ++i)
      aerial.step({}, reference_flight(aerial, i * 0.005), 0.005,
                  (i + 1) * 0.005);
    require(std::abs(aerial.body().getOrigin().z() - 1.1) < 0.01 &&
                aerial.velocity().length() < 0.01,
            "aerial hover");
    for (int i = 400; i < 1100; ++i)
      aerial.step({}, reference_flight(aerial, i * 0.005), 0.005,
                  (i + 1) * 0.005);
    require(aerial.body().getOrigin().x() > -1.4 &&
                aerial.body().getOrigin().z() > 1.17,
            "aerial reference motion");
    Physics falling(c);
    for (int i = 0; i < 40; ++i)
      falling.step({}, {}, 0.005, i * 0.005);
    require(falling.velocity().z() < -1 && falling.body().getOrigin().z() < 1,
            "gravity and thrust response");
    test_device_port();
    std::cout << "step_s,straight_distance_m,analytic_m\n0.020," << coarse
              << ',' << expected << "\n0.005," << fine << ',' << expected
              << "\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
