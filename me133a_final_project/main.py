from typing import Literal

import rclpy
import numpy as np
import tf2_ros

from math import pi, sin, cos, acos, atan2, sqrt, fmod, exp

import xml.etree.ElementTree as ET
import os
from ament_index_python.packages import get_package_share_directory as pkgdir
from me133a_final_project.tasks.linear_task import LinearTask

from asyncio import Future

from me133a_final_project.configuration import Configuration
from me133a_final_project.fruit import FruitType, Fruit
from me133a_final_project.tasks.kin_chain_pos_task import KinChainPosTask
from me133a_final_project.trajectories import quadratic_pos_spline, damped_quadratic_pos_spline
from me133a_final_project.trajectories.const_trajectory import ConstTrajectory
from me133a_final_project.trajectories.spline_trajectory import SplineTrajectory
from me133a_final_project.types import AnyArray
from me133a_final_project.tasks.task import Task
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TwistStamped
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

# Grab the Utilities
from utils.TransformHelpers import *
from utils.TrajectoryUtils import *

# Grab the general fkin from HW5 P6.
from hw5code.KinematicChain import KinematicChain


#
#   Trajectory Generator Node Class
#
#   This inherits all the standard ROS node stuff, but adds an
#   update() method to be called regularly by an internal timer and a
#   shutdown method to stop the timer.
#
#   Arguments are the node name and a future object (to force a shutdown).
#
class TrajectoryNode(Node):
    # Initialization.
    def __init__(self, name, future):
        # Initialize the node and store the future object (to end).
        super().__init__(name)
        self.future = future

        ##############################################################
        # INITIALIZE YOUR TRAJECTORY DATA!

        self.prep_time = 4

        # Define the list of joint names MATCHING THE JOINT NAMES IN THE URDF!

        self.l_arm_joints = [
            "back_bkz",
            "back_bky",
            "back_bkx",
            "l_arm_shz",
            "l_arm_shx",
            "l_arm_ely",
            "l_arm_elx",
            "l_arm_wry",
            "l_arm_wrx",
            "l_arm_wry2",
        ]

        self.r_arm_joints = [
            "back_bkz",
            "back_bky",
            "back_bkx",
            "r_arm_shz",
            "r_arm_shx",
            "r_arm_ely",
            "r_arm_elx",
            "r_arm_wry",
            "r_arm_wrx",
            "r_arm_wry2",
        ]

        self.l_leg_joints = [
            "l_leg_hpz",
            "l_leg_hpx",
            "l_leg_hpy",
            "l_leg_kny",
            "l_leg_aky",
            "l_leg_akx",
        ]

        self.r_leg_joints = [
            "r_leg_hpz",
            "r_leg_hpx",
            "r_leg_hpy",
            "r_leg_kny",
            "r_leg_aky",
            "r_leg_akx",
        ]

        self.back_joints = ["back_bkx", "back_bky", "back_bkz"]

        self.all_joints = list(dict.fromkeys(
            self.l_arm_joints + self.r_arm_joints + self.l_leg_joints + self.r_leg_joints +
            self.back_joints
        ))

        upper_joints = set(self.l_arm_joints + self.r_arm_joints + self.back_joints)
        self.mask_upper_joint = np.array([int(joint in upper_joints) for joint in self.all_joints])

        # Extract Joint Limits from URDF
        urdf_path = os.path.join(pkgdir('me133a_final_project'), 'urdf', 'atlas_v5.urdf')
        etree = ET.parse(urdf_path)
        tree_root = etree.getroot()
        joint_limits = {
            joint.get('name'): (float(lim.get('lower')), float(lim.get('upper')))
            for joint in tree_root.findall('joint')
            if (lim := joint.find('limit')) is not None
        }

        self.q_lower = np.array([joint_limits[name][0] for name in self.all_joints])
        self.q_upper = np.array([joint_limits[name][1] for name in self.all_joints])

        self.q_range = np.abs(self.q_upper - self.q_lower)
        self.q_mid = (self.q_lower + self.q_upper) / 2
        self.q_center_target = (self.q_mid / self.q_range) * self.mask_upper_joint

        self.l_arm_chain = KinematicChain(self, "pelvis", "l_hand", self.l_arm_joints)
        self.r_arm_chain = KinematicChain(self, "pelvis", "r_hand", self.r_arm_joints)
        self.sword_chain = KinematicChain(self, "pelvis", "blade", self.r_arm_joints)
        self.l_leg_chain = KinematicChain(self, "pelvis", "l_foot", self.l_leg_joints)
        self.r_leg_chain = KinematicChain(self, "pelvis", "r_foot", self.r_leg_joints)

        damping = 0.001
        self.l_arm_pos_task = KinChainPosTask(self.l_arm_chain, self.all_joints,
                                              damping_gamma=damping)
        self.r_arm_pos_task = KinChainPosTask(self.r_arm_chain, self.all_joints,
                                              damping_gamma=damping)
        self.sword_task = KinChainPosTask(self.sword_chain, self.all_joints, damping_gamma=damping)

        # Derived tasks
        self.diff_arm_task = self.l_arm_pos_task - self.r_arm_pos_task

        centering_jac = np.diag(1 / self.q_range)
        self.joint_center_task = LinearTask(centering_jac, e_step_scale=1)

        self.tasks: list[Task[int, AnyArray, int]] = [
            self.diff_arm_task,
            self.sword_task,
            self.joint_center_task
        ]

        # Define the matching initial joint/task positions.
        self.q0 = np.radians(np.zeros(len(self.all_joints)))
        self.config = Configuration(self.tasks, self.q0)
        self.qc_dot = np.array([0, 0, 0])
        self.task_p0 = self.config.ps
        self.sword_trajectory = ConstTrajectory(
            0, self.prep_time, self.sword_task.fkin(self.config.q), 3)

        self.sword_drag_factor = .2

        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint and task commands.  Also
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad = tf2_ros.TransformBroadcaster(self)

        self.tffruitbroad = tf2_ros.TransformBroadcaster(self)
        self.curr_fruit = None
        self.fruit_trajectory = None
        self.intercept_tolerance = 0.08
        self.fruit_hit = False
        self.fruit_ctr = 0
        self.fruit_hit_ctr = 0

        # Wait for a connection to happen.  This isn't necessary, but
        # means we don't start until the rest of the system is ready.
        self.get_logger().info("Waiting for a /joint_states subscriber...")
        while not self.count_subscribers('/joint_states'):
            pass

        # Set up the timer to update at 100Hz, with (t=0) occuring in
        # the first update cycle (dt) from now.
        self.dt = 0.01  # 100Hz.
        self.t = -self.dt  # Seconds since start
        self.now = self.get_clock().now()  # ROS time since 1970
        self.timer = self.create_timer(self.dt, self.update)
        self.get_logger().info("Running with dt of %f seconds (%fHz)" %
                               (self.dt, 1 / self.dt))

    def spawn_fruit(self, sword_start=None):
        print("SPAWNING NEW FRUIT")
        fruit_type = np.random.choice(list(FruitType))
        fruit_g = 9.81
        fruit_t0 = self.t
        fruit_p0 = np.array([np.random.uniform(0.75,.9), np.random.uniform(-0.5, 0.5), -0.5])
        fruit_v0 = np.array([
            np.random.uniform(-0.5, 0.5),
            np.random.uniform(-0.5, 0.5),
            np.random.uniform(5.5, 6.5)])
        self.curr_fruit = Fruit(fruit_type, fruit_t0, fruit_p0, fruit_v0, g=fruit_g)
        self.fruit_hit = False
        fruit_flight_time = 1.5 * fruit_v0[2] / fruit_g
        self.fruit_ctr += 1
        pos = self.curr_fruit.p(self.t + fruit_flight_time)
        for i in range(len(pos)):
            pos[i] = min(max(pos[i], -2), 2)

        start_pos = self.sword_task.fkin(self.config.q) if sword_start is None else sword_start[0]
        start_vel = self.sword_task.jac_fun(self.config.q) @ self.qc_dot if sword_start is None else sword_start[1]
        self.sword_trajectory = SplineTrajectory(
            self.t, fruit_flight_time,
            damped_quadratic_pos_spline,
            start_pos,
            start_vel,
            pos,
            self.sword_drag_factor
        )

    def check_intercept(self):
        if self.curr_fruit is None or self.fruit_hit:
            return

        sword_p = self.sword_task.fkin(self.config.q)
        fruit_p = self.curr_fruit.p(self.t)
        if np.linalg.norm(sword_p - fruit_p) <= self.intercept_tolerance:
            print("HIT")
            self.fruit_hit_ctr += 1
            self.fruit_hit = True

    def update_fruit(self):
        if self.sword_trajectory.tf <= self.t:
            sword_p, sword_v = self.sword_trajectory.compute(self.t)
            self.spawn_fruit((sword_p, sword_v))

    # Shutdown
    def shutdown(self):
        # Destroy the timer, then shut down the node.
        self.timer.destroy()
        self.destroy_node()

    # Update - send a new joint command every time step.
    def update(self):
        # Increment time.  We do so explicitly to avoid system jitter.
        self.t = self.t + self.dt
        self.now = self.now + rclpy.time.Duration(seconds=self.dt)

        ##############################################################
        # COMPUTE THE TRAJECTORY AT THIS TIME INSTANCE.
        if self.t > 60:
            self.future.set_result("Trajectory has ended")
            print(f"{self.fruit_hit_ctr} / {self.fruit_ctr} = {self.fruit_hit_ctr / self.fruit_ctr
                                                               * 100} %")
            return

        self.update_fruit()

        locked_hands_target = goto(
            self.t, self.prep_time,
            self.task_p0[0], np.zeros((3,))
        ) if self.t <= self.prep_time else (np.zeros((3,)), np.zeros((3,)))

        joint_center_target = goto(
            self.t, self.prep_time,
            self.task_p0[2], self.q_center_target
        ) if self.t <= self.prep_time else (self.q_center_target, self.q_center_target * 0)

        self.qc_dot = self.config.ikin_step([
            locked_hands_target,
            self.sword_trajectory,
            joint_center_target
        ], self.t, self.dt)

        self.check_intercept()

        ##############################################################
        # Finish by publishing the data (joint and task commands).
        #  qc and qcdot = Joint Commands  as  /joint_states  to view/plot
        #  pd and Rd    = Task pos/orient as  /pose & TF     to view/plot
        #  vd and wd    = Task velocities as  /twist         to      plot
        header = Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.all_joints,  # CHANGE WHEN NOT ALL JOINTS
            position=self.config.q.tolist(),
            velocity=self.qc_dot.tolist()))

        for fruit_type in FruitType:  # TODO: update once we have multiple fruits
            target_Rd = np.eye(3)
            if self.curr_fruit is not None and fruit_type == self.curr_fruit.fruit_type:
                target_pd = self.curr_fruit.p(self.t)
            else:
                target_pd = np.array([0.0, 0.0, -10.0])
            self.tffruitbroad.sendTransform(TransformStamped(
                header=header,
                child_frame_id=fruit_type,
                transform=Transform_from_Rp(target_Rd, target_pd)))


#
#  Main Code
#
def main(args=None):
    # Initialize ROS.
    rclpy.init(args=args)

    # Create a future object to signal when the trajectory ends.
    future = Future()

    # Initialize the trajectory generator node.
    trajectory = TrajectoryNode('trajectory', future)

    # Spin, meaning keep running (taking care of the timer callbacks
    # and message passing), until interrupted or the trajectory is
    # complete (as signaled by the future object).
    rclpy.spin_until_future_complete(trajectory, future)

    # Report the reason for shutting down.
    if future.done():
        trajectory.get_logger().info("Stopping: " + future.result())
    else:
        trajectory.get_logger().info("Stopping: Interrupted")

    # Shutdown the node and ROS.
    trajectory.shutdown()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
