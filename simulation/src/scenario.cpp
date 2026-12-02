#include "p4/sim.hpp"
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>

namespace p4 {
namespace {
constexpr Time max_milliseconds = 86'400'000;
std::string trim(std::string s) {
  const auto start = s.find_first_not_of(" \t\r\n");
  if (start == s.npos)
    return {};
  return s.substr(start, s.find_last_not_of(" \t\r\n") - start + 1);
}
template <class T> T number(const std::string &value) {
  T result{};
  const auto [end, err] =
      std::from_chars(value.data(), value.data() + value.size(), result);
  if (err != std::errc{} || end != value.data() + value.size() ||
      !std::isfinite(double(result)))
    throw std::runtime_error("invalid number: " + value);
  return result;
}
} // namespace
Scenario Scenario::read(const std::filesystem::path &file) {
  std::ifstream input(file);
  if (!input)
    throw std::runtime_error("cannot open scenario: " + file.string());
  Scenario s;
  const std::map<std::string, Time Scenario::*> times{
      {"step_ms", &Scenario::step},
      {"duration_ms", &Scenario::duration},
      {"camera_ms", &Scenario::camera},
      {"imu_ms", &Scenario::imu},
      {"camera_delay_ms", &Scenario::delay},
      {"jitter_ms", &Scenario::jitter},
      {"fault_start_ms", &Scenario::fault_start},
      {"fault_duration_ms", &Scenario::fault_duration}};
  const std::map<std::string, double Scenario::*> scalars{
      {"focal_px", &Scenario::focal},
      {"radius_m", &Scenario::radius},
      {"speed_mps", &Scenario::speed},
      {"slip", &Scenario::slip},
      {"motor_tau_s", &Scenario::motor_tau},
      {"light", &Scenario::light},
      {"image_noise", &Scenario::noise},
      {"imu_noise", &Scenario::imu_noise},
      {"room_scale", &Scenario::room_scale},
      {"mount_height_m", &Scenario::mount_height}};
  std::set<std::string> seen;
  for (std::string line; std::getline(input, line);) {
    line = trim(line.substr(0, line.find('#')));
    if (line.empty())
      continue;
    auto eq = line.find('=');
    if (eq == line.npos)
      throw std::runtime_error("expected key=value: " + line);
    auto key = trim(line.substr(0, eq)), val = trim(line.substr(eq + 1));
    if (!seen.insert(key).second)
      throw std::runtime_error("duplicate setting: " + key);
    if (times.contains(key)) {
      auto value = number<Time>(val);
      if (value < 0 || value > max_milliseconds)
        throw std::runtime_error("invalid milliseconds: " + val);
      s.*times.at(key) = value * ms;
    } else if (scalars.contains(key))
      s.*scalars.at(key) = number<double>(val);
    else if (key == "width")
      s.width = number<int>(val);
    else if (key == "height")
      s.height = number<int>(val);
    else if (key == "version")
      s.version = number<int>(val);
    else if (key == "seed")
      s.seed = number<uint32_t>(val);
    else if (key == "vehicle" && (val == "ground" || val == "aerial"))
      s.aerial = val == "aerial";
    else if (key == "dynamic_object" && (val == "0" || val == "1"))
      s.dynamic_object = val == "1";
    else
      throw std::runtime_error("unknown setting or unsupported value: " + line);
  }
  if (!seen.contains("version") || !seen.contains("vehicle"))
    throw std::runtime_error("version and vehicle required");
  s.validate();
  return s;
}
void Scenario::validate() const {
  for (Time t : {duration, step, camera, imu, delay, jitter, fault_start,
                 fault_duration})
    if (t < 0 || t > max_milliseconds * ms || t % ms != 0)
      throw std::runtime_error("scenario times must be representable in "
                               "nonnegative whole milliseconds up to one day");
  for (double value : {focal, radius, speed, slip, motor_tau, light, noise,
                       imu_noise, room_scale, mount_height})
    if (!std::isfinite(value))
      throw std::runtime_error("nonfinite scenario parameter");
  if (version != 1 || step <= 0 || duration <= 0 || step > 100 * ms ||
      duration % step || camera <= 0 || imu <= 0 || camera % step ||
      imu % step || width < 16 || height < 16 || width > 4096 ||
      height > 4096 || focal < 4 || focal > 5000 || radius < 0.5 ||
      radius > 2 || speed <= 0 || speed > 1.5 || slip < 0 || slip > 1 ||
      motor_tau <= 0 || motor_tau > 5 || light < 0 || light > 2 || noise < 0 ||
      noise > 100 || imu_noise < 0 || imu_noise > 5 || room_scale < 1 ||
      room_scale > 3 || mount_height < 0.1 || mount_height > 1.5)
    throw std::runtime_error("scenario exceeds supported model range or time "
                             "periods do not align with physics ticks");
}
uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  return x ^ (x >> 16);
}
double noise_sample(uint32_t seed, uint64_t sample, unsigned channel) {
  auto h = hash32(seed ^ hash32(uint32_t(sample)) ^
                  hash32(uint32_t(sample >> 32) + 0x1357U) ^
                  hash32(channel + 0x8642U));
  return double(h) / 4294967295.0 * 2.0 - 1.0;
}
Scene room(const Scenario &s) {
  Scene boxes;
  const auto add = [&](double x, double y, double z, double X, double Y,
                       double Z) {
    boxes.push_back(
        {{btScalar(x * s.room_scale), btScalar(y * s.room_scale), btScalar(z)},
         {btScalar(X * s.room_scale), btScalar(Y * s.room_scale), btScalar(Z)},
         int(boxes.size() + 1)});
  };
  add(-4, -3, -0.1, 4, 3, 0);
  add(-4, -3, 2.6, 4, 3, 2.7);
  add(-4, -3, 0, -3.9, 3, 2.6);
  add(3.9, -3, 0, 4, 3, 2.6);
  add(-4, -3, 0, 4, -2.9, 2.6);
  add(-4, 2.9, 0, 4, 3, 2.6);
  add(-0.06, -0.70, 0, 0.06, 0.70, 2.6);
  add(-0.06, -3, 0, 0.06, -2.25, 2.6);
  add(-0.06, 2.25, 0, 0.06, 3, 2.6);
  add(2.3, 1.0, 0, 3.1, 2.4, 1.3);
  add(-3.1, 0.8, 0, -2.4, 2.1, 1.8);
  add(-3.5, -2.4, 0, -2.6, -1.5, 0.8);
  add(2.4, -2.3, 0, 3.15, -1.2, 1.1);
  return boxes;
}
Box moving_box(double t, const Scenario &s) {
  const btScalar x = 2.1 * s.room_scale, y = 0.7 * std::sin(t * 0.6);
  return {{x - 0.13f, y - 0.14f, 0}, {x + 0.13f, y + 0.14f, 1.3f}, 34};
}
} // namespace p4
