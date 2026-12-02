#pragma once
#include <array>
#include <btBulletDynamicsCommon.h>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace p4 {
using Time = std::int64_t;
constexpr Time ms = 1'000'000;
struct Scenario {
  int version = 1, width = 320, height = 240;
  uint32_t seed = 41873;
  Time duration = 23500 * ms, step = 10 * ms, camera = 100 * ms, imu = 10 * ms;
  Time delay = 24 * ms, jitter = 4 * ms, fault_start = 1800 * ms,
       fault_duration = 600 * ms;
  double focal = 220, radius = 1.45, speed = 0.55, slip = 0, motor_tau = 0.08;
  double light = 1, noise = 0, imu_noise = 0.004, room_scale = 1,
         mount_height = 0.65;
  bool aerial = false, dynamic_object = true;
  static Scenario read(const std::filesystem::path &);
  void validate() const;
};
struct Box {
  btVector3 low, high;
  int material;
};
using Scene = std::vector<Box>;
Scene room(const Scenario &);
Box moving_box(double seconds, const Scenario &);
uint32_t hash32(uint32_t);
double noise_sample(uint32_t seed, uint64_t sample, unsigned channel);

struct Drive {
  double linear = 0, angular = 0;
};
struct Flight {
  btVector3 body_torque{0, 0, 0};
  double thrust_n = 0;
};
struct CameraPose {
  btVector3 origin;
  btMatrix3x3 optical_to_world;
};
struct Imu {
  btVector3 accel, gyro;
};
// Synchronous software-in-the-loop port. Deliveries run in logical time order.
// Image paths point to the completed payload in the observation spool.
class DevicePort {
public:
  virtual ~DevicePort() = default;
  virtual void camera_delivered(Time, Time, const std::filesystem::path &,
                                const std::filesystem::path &) {}
  virtual void imu_delivered(Time, Time, Imu) {}
  virtual void camera_unavailable(Time) {}
  virtual std::optional<Drive> command(Time) { return std::nullopt; }
};
class Physics {
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  explicit Physics(const Scenario &);
  ~Physics();
  void step(Drive, Flight, double dt, double next_time);
  CameraPose camera() const;
  btTransform body() const;
  btVector3 velocity() const;
  btVector3 angular_velocity() const;
  Imu ideal_imu() const;
};
Drive reference_drive(const Scenario &, double seconds);
Flight reference_flight(const Physics &, double seconds);
struct Image {
  int width, height;
  std::vector<uint8_t> rgb;
  std::vector<uint16_t> depth;
};
Image render(const Scenario &, const Scene &, CameraPose, uint64_t sample,
             bool tiled = true);
void run(const Scenario &, const std::filesystem::path &,
         const std::string &mode, DevicePort *port = nullptr);
void benchmark(const Scenario &, int repetitions);
} // namespace p4
