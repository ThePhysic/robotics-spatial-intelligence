#include "p4/sim.hpp"
#include <fstream>
#include <iostream>
#include <sstream>

namespace {
class DriveLog final : public p4::DevicePort {
  std::ifstream source;
  std::optional<p4::Drive> command(p4::Time now) override {
    std::string line;
    if (!std::getline(source, line))
      throw std::runtime_error("drive log ended early");
    std::istringstream row(line);
    p4::Time t;
    char comma1, comma2;
    p4::Drive d;
    if (!(row >> t >> comma1 >> d.linear >> comma2 >> d.angular) ||
        comma1 != ',' || comma2 != ',' || t != now ||
        !std::isfinite(d.linear) || !std::isfinite(d.angular) ||
        (row >> std::ws && !row.eof()))
      throw std::runtime_error("invalid drive sample at " +
                               std::to_string(now));
    return d;
  }

public:
  DriveLog(const std::filesystem::path &path, const p4::Scenario &c)
      : source(path) {
    std::string header;
    std::getline(source, header);
    if (!header.empty() && header.back() == '\r')
      header.pop_back();
    if (header != "capture_ns,linear_mps,angular_rps")
      throw std::runtime_error("incompatible drive log");
    auto rows = source.tellg();
    if (!c.aerial)
      for (p4::Time t = 0; t < c.duration; t += c.step)
        command(t);
    std::string extra;
    if (std::getline(source, extra))
      throw std::runtime_error("extra drive samples");
    source.clear();
    source.seekg(rows);
  }
};
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc >= 4 &&
        (std::string(argv[1]) == "run" || std::string(argv[1]) == "replay")) {
      auto cfg = std::filesystem::path(argv[2]);
      std::filesystem::path drive_log;
      std::string mode = "offline";
      for (int i = 4; i < argc; i += 2) {
        if (i + 1 >= argc)
          throw std::invalid_argument("missing option value");
        if (std::string(argv[i]) == "--mode")
          mode = argv[i + 1];
        else if (std::string(argv[i]) == "--drive" &&
                 std::string(argv[1]) == "run")
          drive_log = argv[i + 1];
        else
          throw std::invalid_argument("unsupported option");
      }
      if (std::string(argv[1]) == "replay") {
        if (std::filesystem::exists(cfg / "INCOMPLETE"))
          throw std::runtime_error("cannot reproduce incomplete run");
        drive_log = cfg / "drive.csv";
        cfg /= "scenario.cfg";
      }
      auto c = p4::Scenario::read(cfg);
      std::unique_ptr<DriveLog> port;
      if (!drive_log.empty())
        port = std::make_unique<DriveLog>(drive_log, c);
      p4::run(c, argv[3], mode, port.get());
    } else if ((argc == 3 || argc == 4) && std::string(argv[1]) == "benchmark")
      p4::benchmark(p4::Scenario::read(argv[2]),
                    argc == 4 ? std::stoi(argv[3]) : 5);
    else
      throw std::runtime_error(
          "usage: p4-sim run SCENARIO NEW_DIR [--mode offline|realtime|step] "
          "[--drive FILE] | replay RUN NEW_DIR | benchmark SCENARIO [REPS]");
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "p4-sim: " << e.what() << '\n';
    return 1;
  }
}
