#include "p4/sim.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace p4 {
namespace {
constexpr double gravity = 9.80665, flight_mass = 1.4;
constexpr double wheel_radius = 0.065, axle = 0.32, wheel_limit = 25;
const btMatrix3x3 optical_mount(0, 0, 1, -1, 0, 0, 0, -1, 0);
btTransform at(btVector3 origin) {
  return btTransform(btQuaternion::getIdentity(), origin);
}
} // namespace

struct Physics::Impl {
  Scenario config;
  btDefaultCollisionConfiguration collision;
  btCollisionDispatcher dispatcher{&collision};
  btDbvtBroadphase broadphase;
  btSequentialImpulseConstraintSolver solver;
  btDiscreteDynamicsWorld world{&dispatcher, &broadphase, &solver, &collision};
  std::vector<std::unique_ptr<btCollisionShape>> shapes;
  std::vector<std::unique_ptr<btRigidBody>> bodies;
  btRigidBody *robot = nullptr;
  btRigidBody *mover = nullptr;
  btVector3 acceleration{0, 0, 0};
  double left = 0, right = 0, thrust = flight_mass * gravity;

  btRigidBody *box(btVector3 half, btVector3 center, double mass) {
    auto shape = std::make_unique<btBoxShape>(half);
    btVector3 inertia(0, 0, 0);
    if (mass)
      shape->calculateLocalInertia(mass, inertia);
    btRigidBody::btRigidBodyConstructionInfo info(mass, nullptr, shape.get(),
                                                  inertia);
    info.m_startWorldTransform = at(center);
    auto rigid = std::make_unique<btRigidBody>(info);
    rigid->setActivationState(DISABLE_DEACTIVATION);
    world.addRigidBody(rigid.get());
    shapes.push_back(std::move(shape));
    bodies.push_back(std::move(rigid));
    return bodies.back().get();
  }
  explicit Impl(const Scenario &c) : config(c) {
    config.validate();
    world.setGravity({0, 0, -gravity});
    world.getSolverInfo().m_numIterations = 12;
    auto add = [&](Box b) {
      return box((b.high - b.low) / 2, (b.high + b.low) / 2, 0);
    };
    for (auto b : room(c))
      add(b);
    if (c.dynamic_object) {
      mover = add(moving_box(0, c));
      mover->setCollisionFlags(
          (mover->getCollisionFlags() & ~btCollisionObject::CF_STATIC_OBJECT) |
          btCollisionObject::CF_KINEMATIC_OBJECT);
    }
    if (c.aerial)
      robot = box({0.18f, 0.18f, 0.06f}, {-1.7f, -0.7f, 1.1f}, flight_mass);
    else {
      robot = box({0.20f, 0.17f, 0.10f}, {0, btScalar(-c.radius), 0.14f}, 3.0);
      robot->setLinearFactor({1, 1, 0});
      robot->setAngularFactor({0, 0, 1});
    }
  }
  ~Impl() {
    for (auto &b : bodies)
      world.removeRigidBody(b.get());
  }
};

Physics::Physics(const Scenario &c) : impl(std::make_unique<Impl>(c)) {}
Physics::~Physics() = default;
btTransform Physics::body() const { return impl->robot->getWorldTransform(); }
btVector3 Physics::velocity() const { return impl->robot->getLinearVelocity(); }
btVector3 Physics::angular_velocity() const {
  return impl->robot->getAngularVelocity();
}
CameraPose Physics::camera() const {
  auto b = body();
  const double h =
      impl->config.aerial ? 0.03 : impl->config.mount_height - 0.14;
  return {b * btVector3(0, 0, btScalar(h)), b.getBasis() * optical_mount};
}
Imu Physics::ideal_imu() const {
  auto inv = body().getBasis().transpose();
  return {inv * (impl->acceleration - btVector3(0, 0, -gravity)),
          inv * angular_velocity()};
}
void Physics::step(Drive drive, Flight flight, double dt, double next_time) {
  if (!std::isfinite(drive.linear) || !std::isfinite(drive.angular) ||
      !std::isfinite(flight.thrust_n) ||
      !std::isfinite(flight.body_torque.length2()) || !(dt > 0 && dt <= 0.1) ||
      !std::isfinite(next_time) || next_time < 0)
    throw std::invalid_argument(
        "nonfinite control or invalid physics interval");
  auto &w = *impl;
  auto b = body();
  auto before = velocity();
  if (w.mover) {
    auto box = moving_box(next_time, w.config);
    w.mover->setWorldTransform(at((box.low + box.high) / 2));
    w.world.updateSingleAabb(w.mover);
  }
  if (!w.config.aerial) {
    const auto motor = [&](double velocity, double input) {
      double target =
          std::clamp(input / wheel_radius, -wheel_limit, wheel_limit);
      return velocity +
             (target - velocity) * (-std::expm1(-dt / w.config.motor_tau));
    };
    w.left = motor(w.left, drive.linear - drive.angular * axle / 2);
    w.right = motor(w.right, drive.linear + drive.angular * axle / 2);
    double gain = wheel_radius * (1 - w.config.slip);
    w.robot->setLinearVelocity(b.getBasis().getColumn(0) *
                               btScalar((w.left + w.right) * gain / 2));
    w.robot->setAngularVelocity(
        {0, 0, btScalar((w.right - w.left) * gain / axle)});
  } else {
    w.thrust += (std::clamp(flight.thrust_n, 0.0, 2 * flight_mass * gravity) -
                 w.thrust) *
                (-std::expm1(-dt / 0.035));
    w.robot->applyCentralForce(b.getBasis().getColumn(2) * btScalar(w.thrust));
    auto t = flight.body_torque;
    for (int i = 0; i < 3; ++i)
      t[i] = std::clamp(t[i], btScalar(-0.35), btScalar(0.35));
    w.robot->applyTorque(b.getBasis() * t);
  }
  w.world.stepSimulation(btScalar(dt), 0);
  w.acceleration = (velocity() - before) / btScalar(dt);
}
Drive reference_drive(const Scenario &c, double t) {
  if (t < 2.6)
    return {};
  return {c.speed, c.speed / c.radius};
}
Flight reference_flight(const Physics &physics, double t) {
  auto pose = physics.body();
  double u = std::max(0.0, t - 2.0);
  const btVector3 target(-1.7 + 0.32 * (1 - std::cos(0.85 * u)),
                         -0.7 + 0.18 * std::sin(0.7 * u),
                         1.1 + 0.12 * (1 - std::cos(u)));
  const btVector3 force = (target - pose.getOrigin()) * 3.0f -
                          physics.velocity() * 2.5f + btVector3(0, 0, gravity);
  const btVector3 up = pose.getBasis().getColumn(2);
  auto desired_yaw = 0.30 * std::sin(u * 0.6);
  auto forward = pose.getBasis().getColumn(0);
  auto yaw_err = std::remainder(
      desired_yaw - std::atan2(forward.y(), forward.x()), 2 * SIMD_PI);
  auto torque = up.cross(force.normalized()) * 0.32f +
                btVector3(0, 0, btScalar(yaw_err * 0.09)) -
                physics.angular_velocity() * 0.10f;
  return {pose.getBasis().transpose() * torque, flight_mass * force.dot(up)};
}
} // namespace p4
