#include "p4/sim.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace p4 {
namespace {
constexpr int tile_size = 16;
struct Hit {
  double depth = 65;
  int face = 0, material = 0;
};

// Test a half-line with parametric optical z. Parallel slab tests are exact.
void intersect(const Box &b, const btVector3 &origin, const btVector3 &ray,
               const std::array<double, 3> &inverse, Hit &best) {
  double enter = -1e30, exit = best.depth;
  int face = 0;
  for (int axis = 0; axis < 3; ++axis) {
    if (std::abs(ray[axis]) < 1e-12) {
      if (origin[axis] < b.low[axis] || origin[axis] > b.high[axis])
        return;
      continue;
    }
    const double a = (b.low[axis] - origin[axis]) * inverse[axis];
    const double c = (b.high[axis] - origin[axis]) * inverse[axis];
    double near = std::min(a, c);
    if (near > enter) {
      enter = near;
      face = 2 * axis + (a > c);
    }
    exit = std::min(exit, std::max(a, c));
    if (enter > exit)
      return;
  }
  if (enter > 0.025 && enter < best.depth)
    best = {enter, face, b.material};
}
std::vector<std::vector<size_t>> tiles(const Scenario &c, const Scene &scene,
                                       CameraPose camera, bool tiled) {
  int nx = (c.width + tile_size - 1) / tile_size,
      ny = (c.height + tile_size - 1) / tile_size;
  std::vector<std::vector<size_t>> bins(nx * ny);
  const auto inv = camera.optical_to_world.transpose();
  for (size_t i = 0; i < scene.size(); ++i) {
    const auto &b = scene[i];
    int x0 = 0, y0 = 0, x1 = nx - 1, y1 = ny - 1;
    if (tiled) {
      double min_z = 1e30, max_z = -1e30;
      double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
      for (int bits = 0; bits < 8; ++bits) {
        btVector3 corner;
        for (int k = 0; k < 3; ++k)
          corner[k] = bits & (1 << k) ? b.high[k] : b.low[k];
        auto p = inv * (corner - camera.origin);
        min_z = std::min(min_z, double(p.z()));
        max_z = std::max(max_z, double(p.z()));
        if (p.z() <= 0.025)
          continue;
        double u = c.focal * p.x() / p.z() + (c.width - 1) * 0.5;
        double v = c.focal * p.y() / p.z() + (c.height - 1) * 0.5;
        min_x = std::min(min_x, u);
        max_x = std::max(max_x, u);
        min_y = std::min(min_y, v);
        max_y = std::max(max_y, v);
      }
      if (max_z < 0.025)
        continue;
      // A box crossing the near plane conservatively covers all tiles.
      if (min_z > 0.025) {
        x0 = std::max(0, int(std::floor((min_x - 1) / tile_size)));
        y0 = std::max(0, int(std::floor((min_y - 1) / tile_size)));
        x1 = std::min(x1, int(std::floor((max_x + 1) / tile_size)));
        y1 = std::min(y1, int(std::floor((max_y + 1) / tile_size)));
      }
    }
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x)
        bins[y * nx + x].push_back(i);
  }
  return bins;
}
uint32_t pattern(double u, double v, double cells, uint32_t key) {
  auto ix = uint32_t(int(std::floor(u * cells))),
       iy = uint32_t(int(std::floor(v * cells)));
  return hash32(key ^ (ix * 0x68bc21ebU) ^ (iy * 0x02e5be93U));
}
std::array<uint8_t, 3> surface(const Hit &hit, btVector3 point,
                               const Scenario &c, double noise) {
  int axis = hit.face / 2;
  double u = point[axis == 0 ? 1 : 0], v = point[axis == 2 ? 1 : 2];
  uint32_t key = c.seed ^ hash32(hit.material * 13U + hit.face);
  // Three physical feature scales with unique edge junctions on each face.
  auto mural = pattern(u, v, 1.15, key);
  auto inlay = pattern(u + 0.19, v - 0.27, 4.8, key + 1);
  auto grain = pattern(u, v, 12.5, key + 2);
  double value = 24 + (mural % 100) + (inlay % 84) + (grain % 44);
  std::array<uint8_t, 3> rgb{};
  for (unsigned k = 0; k < 3; ++k) {
    double tint = 0.72 + 0.28 * ((mural >> (k * 8)) & 255) / 255;
    rgb[k] = uint8_t(std::clamp(c.light * tint * value + noise, 0.0, 255.0));
  }
  return rgb;
}
} // namespace
Image render(const Scenario &c, const Scene &scene, CameraPose camera,
             uint64_t sample, bool tiled) {
  Image out{c.width, c.height,
            std::vector<uint8_t>(size_t(c.width) * c.height * 3),
            std::vector<uint16_t>(size_t(c.width) * c.height)};
  auto bins = tiles(c, scene, camera, tiled);
  int nx = (c.width + tile_size - 1) / tile_size;
  double cx = (c.width - 1) * 0.5, cy = (c.height - 1) * 0.5;
  for (int y = 0; y < c.height; ++y)
    for (int x = 0; x < c.width; ++x) {
      size_t pixel = size_t(y) * c.width + x;
      auto ray = camera.optical_to_world *
                 btVector3((x - cx) / c.focal, (y - cy) / c.focal, 1);
      std::array<double, 3> inv{};
      for (int k = 0; k < 3; ++k)
        if (std::abs(ray[k]) >= 1e-12)
          inv[k] = 1.0 / ray[k];
      Hit hit;
      for (auto i : bins[(y / tile_size) * nx + x / tile_size])
        intersect(scene[i], camera.origin, ray, inv, hit);
      if (!hit.material)
        continue;
      out.depth[pixel] = uint16_t(std::lround(hit.depth * 1000));
      auto p = camera.origin + ray * btScalar(hit.depth);
      double noise =
          c.noise ? c.noise * noise_sample(c.seed, sample, uint32_t(pixel)) : 0;
      auto rgb = surface(hit, p, c, noise);
      std::copy(rgb.begin(), rgb.end(), out.rgb.begin() + 3 * pixel);
    }
  return out;
}
} // namespace p4
