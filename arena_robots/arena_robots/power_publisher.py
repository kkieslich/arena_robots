"""Power publisher node"""

from __future__ import annotations

import math

import rclpy
from arena_rclpy_mixins.lazy import LazyPublisher
from arena_rclpy_mixins.params import Param, Range, declare
from arena_rclpy_mixins.spin import spin_node
from arena_robots_msgs.msg import Energy, Power
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from arena_robots.acoustic_profile import default_profile

#: odometry older than this, against the joint state's stamp, counts as standing still
ODOM_MAX_AGE_S = 1.0


class PowerPublisher(Node):
    """Instantaneous power and integrated energy from joint effort and velocity, battery charge set by `~/soc_percent`, refilled by `~/charge_power` in W, and its capacity overridden by `~/battery_capacity_wh`.

    A joint state with neither velocity nor effort (flatsim) has no drive power of its own: then the driving power is
    estimated from `odom` as `odometry_linear_w_per_mps * |v| + odometry_angular_w_per_radps * |omega|`, in electrical W,
    when either coefficient is above 0. A joint state with velocity or effort never gets the estimate, so nothing counts twice.
    """

    def __init__(self, *, parameter_overrides: list[Parameter] | None = None, namespace: str | None = None) -> None:
        super().__init__("power_publisher", namespace=namespace, parameter_overrides=parameter_overrides)

        self._static_power_w: float = declare(self, Param[float]("static_power_w", 0.0, "Constant baseline power draw in W.", constraint=Range(lo=0.0))).value
        self._efficiency: float = declare(self, Param[float]("drivetrain_efficiency", 1.0, "Drivetrain efficiency dividing the mechanical power.", constraint=Range(lo=0.0, lo_open=True))).value
        self._heating_coeff: float = declare(self, Param[float]("heating_coefficient_ch", 0.0, "Thermal power per squared joint torque in W/Nm^2.", constraint=Range(lo=0.0))).value
        self._configured_capacity_wh: float = declare(self, Param[float]("battery_capacity_wh", 0.0, "Battery capacity in Wh (0 = unknown).", constraint=Range(lo=0.0))).value
        self._battery_capacity_wh: float = self._configured_capacity_wh
        self._max_torque_nm: float = declare(self, Param[float]("max_joint_torque_nm", default_profile()["max_joint_torque_nm"], "Joint torque clamp in Nm (0 = no clamp).", constraint=Range(lo=0.0))).value
        self._filter_tau_s: float = declare(self, Param[float]("filter_tau_s", 0.125, "Time constant of the power low-pass filter in s (0 = unfiltered).", constraint=Range(lo=0.0))).value

        # Physical drivetrain & rolling resistance parameters
        self._drivetrain_damping: float = declare(self, Param[float]("drivetrain_damping", 0.0, "Viscous drivetrain damping torque per joint velocity in Nm*s/rad.", constraint=Range(lo=0.0))).value
        self._drivetrain_friction: float = declare(self, Param[float]("drivetrain_friction", 0.0, "Coulomb drivetrain friction torque in Nm.", constraint=Range(lo=0.0))).value
        self._rolling_resistance_crr: float = declare(self, Param[float]("rolling_resistance_crr", 0.0, "Rolling resistance coefficient of the wheels.", constraint=Range(lo=0.0))).value
        self._robot_mass_kg: float = declare(self, Param[float]("robot_mass_kg", 0.0, "Robot mass in kg, used for rolling resistance (0 = none).", constraint=Range(lo=0.0))).value
        self._wheel_radius_m: float = declare(self, Param[float]("wheel_radius_m", 0.0, "Wheel radius in m, used for rolling resistance (0 = none).", constraint=Range(lo=0.0))).value
        self._num_wheels: int = declare(self, Param[int]("num_wheels", 1, "Number of wheels sharing the rolling resistance (0 = no rolling resistance).", constraint=Range(lo=0))).value

        # Driving power estimated from odometry, only for joint states without velocity and effort
        self._odom_linear_w_per_mps: float = declare(self, Param[float]("odometry_linear_w_per_mps", 0.0, "Electrical driving power per m/s of odometry speed in W*s/m, used when joint states carry no velocity or effort (0 = off).", constraint=Range(lo=0.0))).value
        self._odom_angular_w_per_radps: float = declare(self, Param[float]("odometry_angular_w_per_radps", 0.0, "Electrical driving power per rad/s of odometry yaw rate in W*s/rad, used when joint states carry no velocity or effort (0 = off).", constraint=Range(lo=0.0))).value
        self._estimates_from_odometry: bool = self._odom_linear_w_per_mps > 0.0 or self._odom_angular_w_per_radps > 0.0
        self._odom: tuple[float, float, float] | None = None  # stamp in s, |v| in m/s, |omega| in rad/s

        if self._num_wheels > 0 and self._robot_mass_kg > 0.0 and self._wheel_radius_m > 0.0:
            self._tau_roll_per_wheel: float = (self._rolling_resistance_crr * self._robot_mass_kg * 9.81 * self._wheel_radius_m) / float(self._num_wheels)
        else:
            self._tau_roll_per_wheel = 0.0

        self._filtered_mech_w: float = 0.0
        self._filtered_therm_w: float = 0.0
        self._last_time: float | None = None
        self._total_energy_consumed_wh: float = 0.0
        # the stored charge as a fraction of the capacity, so a new capacity keeps the percentage whether it comes before or after a setpoint
        self._soc_fraction: float = 1.0
        self._charge_power_w: float = 0.0
        self._warned_empty_effort: bool = False

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._power_pub: LazyPublisher[Power] = LazyPublisher(self.create_publisher(Power, "~/power", qos))
        self._energy_pub: LazyPublisher[Energy] = LazyPublisher(self.create_publisher(Energy, "~/energy", qos))

        self.create_subscription(JointState, "joint_states", self._on_joint_state, qos)
        if self._estimates_from_odometry:
            self.create_subscription(Odometry, "odom", self._on_odom, qos)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Float64, "~/charge_power", self._on_charge_power, latched)
        self.create_subscription(Float64, "~/soc_percent", self._on_soc_percent, latched)
        self.create_subscription(Float64, "~/battery_capacity_wh", self._on_battery_capacity_wh, latched)

        self.get_logger().info(
            f"PowerPublisher ready: static={self._static_power_w:.1f} W, "
            f"efficiency={self._efficiency}, c_h={self._heating_coeff}, "
            f"tau_max={self._max_torque_nm:.1f} Nm, filter_tau={self._filter_tau_s:.3f} s, "
            f"battery={self._battery_capacity_wh} Wh, "
            f"losses(b={self._drivetrain_damping}, tau_f={self._drivetrain_friction}, tau_roll={self._tau_roll_per_wheel:.4f} Nm), "
            f"odometry estimate={self._odom_linear_w_per_mps} W per m/s, {self._odom_angular_w_per_radps} W per rad/s"
        )

    def _on_charge_power(self, msg: Float64) -> None:
        self._charge_power_w = msg.data

    @property
    def _stored_energy_wh(self) -> float:
        """The stored charge in Wh."""
        return self._soc_fraction * self._battery_capacity_wh

    def _on_soc_percent(self, msg: Float64) -> None:
        self._soc_fraction = min(max(msg.data / 100.0, 0.0), 1.0)

    def _on_battery_capacity_wh(self, msg: Float64) -> None:
        """Run on a battery of this many Wh, the configured `battery_capacity_wh` when 0 or less, keeping the charge in percent."""
        if not math.isfinite(msg.data):
            self.get_logger().warning(f"ignoring a battery capacity of {msg.data} Wh")
            return
        capacity = msg.data if msg.data > 0.0 else self._configured_capacity_wh
        if capacity != self._battery_capacity_wh:
            self.get_logger().info(f"battery capacity {capacity} Wh (configured {self._configured_capacity_wh} Wh), charge kept at {self._soc_fraction * 100.0:.1f} %")
        self._battery_capacity_wh = capacity

    def _on_odom(self, msg: Odometry) -> None:
        stamp = msg.header.stamp
        twist = msg.twist.twist
        self._odom = (stamp.sec + stamp.nanosec * 1e-9, math.hypot(twist.linear.x, twist.linear.y), abs(twist.angular.z))

    def _odometry_drive_power_w(self, now: float) -> float:
        """Electrical driving power from the latest odometry, 0 without odometry within ODOM_MAX_AGE_S of `now`."""
        if self._odom is None:
            return 0.0
        stamp, speed, turn = self._odom
        if abs(now - stamp) > ODOM_MAX_AGE_S:
            return 0.0
        return self._odom_linear_w_per_mps * speed + self._odom_angular_w_per_radps * turn

    def _on_joint_state(self, msg: JointState) -> None:
        stamp = msg.header.stamp
        current_time = stamp.sec + stamp.nanosec * 1e-9

        n_joints = len(msg.name)
        has_effort = len(msg.effort) > 0
        has_velocity = len(msg.velocity) > 0

        estimated = not has_effort and not has_velocity and self._estimates_from_odometry

        if not has_effort and not self._warned_empty_effort:
            if estimated:
                self.get_logger().warning("JointState carries no velocity or effort, the driving power is estimated from odometry.")
            else:
                self.get_logger().warning("JointState carries no effort, mechanical and thermal power stay zero until it is published.")
            self._warned_empty_effort = True

        joint_names: list[str] = []
        joint_mech: list[float] = []
        joint_therm: list[float] = []
        joint_total: list[float] = []

        for i in range(n_joints):
            name = msg.name[i]  # pyright: ignore[reportIndexIssue]
            raw_effort = msg.effort[i] if i < len(msg.effort) else 0.0
            velocity = msg.velocity[i] if i < len(msg.velocity) else 0.0

            # Torque saturation clamping to eliminate unphysical Gazebo impulse spikes
            if self._max_torque_nm > 0.0:
                effort = max(-self._max_torque_nm, min(self._max_torque_nm, raw_effort))
            else:
                effort = raw_effort

            # Parasitic mechanical drag (coulomb friction + viscous damping + rolling resistance)
            if abs(velocity) > 1e-4:
                tau_parasitic = self._drivetrain_friction + self._drivetrain_damping * abs(velocity) + self._tau_roll_per_wheel
            else:
                tau_parasitic = 0.0

            total_effort = abs(effort) + tau_parasitic
            p_mech = (total_effort * abs(velocity)) / self._efficiency
            p_therm = self._heating_coeff * total_effort * total_effort

            joint_names.append(name)
            joint_mech.append(p_mech)
            joint_therm.append(p_therm)
            joint_total.append(p_mech + p_therm)

        total_mech_raw = math.fsum(joint_mech) + (self._odometry_drive_power_w(current_time) if estimated else 0.0)
        total_therm_raw = math.fsum(joint_therm)

        # 125ms EMA low-pass filtering (conserves total energy while spreading transient impulses)
        if self._last_time is not None and self._filter_tau_s > 0.0:
            dt = max(current_time - self._last_time, 1e-6)
            alpha = 1.0 - math.exp(-dt / self._filter_tau_s)
            self._filtered_mech_w += alpha * (total_mech_raw - self._filtered_mech_w)
            self._filtered_therm_w += alpha * (total_therm_raw - self._filtered_therm_w)
        else:
            self._filtered_mech_w = total_mech_raw
            self._filtered_therm_w = total_therm_raw

        total_mech = self._filtered_mech_w
        total_therm = self._filtered_therm_w
        total_power = self._static_power_w + total_mech + total_therm

        if self._last_time is not None:
            dt = current_time - self._last_time
            if dt > 0.0:
                self._total_energy_consumed_wh += (total_power * dt) / 3600.0
                if self._battery_capacity_wh > 0.0:
                    self._soc_fraction = min(max(self._soc_fraction + ((self._charge_power_w - total_power) * dt) / 3600.0 / self._battery_capacity_wh, 0.0), 1.0)
        self._last_time = current_time

        def power() -> Power:
            power_msg = Power()
            power_msg.header = msg.header
            power_msg.total_power_w = total_power
            power_msg.static_power_w = self._static_power_w
            power_msg.total_mechanical_power_w = total_mech
            power_msg.total_thermal_power_w = total_therm
            power_msg.joint_names = joint_names
            power_msg.joint_mechanical_power_w = joint_mech
            power_msg.joint_thermal_power_w = joint_therm
            power_msg.joint_total_power_w = joint_total
            return power_msg

        def energy() -> Energy:
            soc = self._soc_fraction * 100.0 if self._battery_capacity_wh > 0.0 else 0.0
            energy_msg = Energy()
            energy_msg.header = msg.header
            energy_msg.total_energy_consumed_wh = self._total_energy_consumed_wh
            energy_msg.battery_soc_percent = soc
            return energy_msg

        self._power_pub.publish(power)
        self._energy_pub.publish(energy)


def main() -> None:
    rclpy.init()
    node = PowerPublisher()
    try:
        spin_node(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
