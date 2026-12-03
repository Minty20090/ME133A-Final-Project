from typing import Literal

import rclpy
import numpy as np
import tf2_ros

from math import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio import Future

from me133a_final_project.configuration import Configuration
from me133a_final_project.tasks.kin_chain_pos_task import KinChainPosTask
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

        self.prep_time = 2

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

        self.all_joints = list(dict.fromkeys(
                self.l_arm_joints + self.r_arm_joints + self.l_leg_joints + self.r_leg_joints +
                ["back_bkx", "back_bky", "back_bkz"]
        ))

        self.l_arm_chain = KinematicChain(self, "pelvis", "l_hand", self.l_arm_joints)
        self.r_arm_chain = KinematicChain(self, "pelvis", "sword", self.r_arm_joints)
        self.l_leg_chain = KinematicChain(self, "pelvis", "l_foot", self.l_leg_joints)
        self.r_leg_chain = KinematicChain(self, "pelvis", "r_foot", self.r_leg_joints)

        self.l_arm_pos_task = KinChainPosTask(self.l_arm_chain, self.all_joints)
        self.r_arm_pos_task = KinChainPosTask(self.r_arm_chain, self.all_joints)

        # Derived tasks
        self.diff_arm_task = self.l_arm_pos_task - self.r_arm_pos_task
        self.mean_arm_task = (self.l_arm_pos_task + self.r_arm_pos_task) / 2

        self.tasks: list[Task[int, AnyArray, int]] = [self.diff_arm_task, self.r_arm_pos_task]

        # Define the matching initial joint/task positions.
        self.q0 = np.radians(np.zeros(len(self.all_joints)))
        self.config = Configuration(self.tasks, self.q0)
        self.task_p0 = self.config.ps

        ##############################################################
        # Setup the logistics of the node:
        # Add publishers to send the joint and task commands.  Also
        # add a TF broadcaster, so the desired pose appears in RVIZ.
        self.pubjoint = self.create_publisher(JointState, '/joint_states', 10)
        self.pubpose = self.create_publisher(PoseStamped, '/pose', 10)
        self.pubtwist = self.create_publisher(TwistStamped, '/twist', 10)
        self.tfbroad = tf2_ros.TransformBroadcaster(self)

        self.tffruitbroad = tf2_ros.TransformBroadcaster(self)
        self.fruits = ["apple", "orange", "watermelon"]
        self.curr_fruit = None
        self.curr_fruit_start = 0.0
        self.fruit_start_pos = np.zeros(3)
        self.fruit_velocity = np.zeros(3)
        self.fruit_gravity = 9.81
        self.fruit_pd = np.zeros(3)
        self.fruit_Rd = Reye()
        self.fruit_time = 60
        self.fruit_flight_time = 5

        self.intercept_pos = None
        self.intercept_Rd = None
        self.intercept_time = None
        
        self.grip_target = None
        self.robot_starting_pos = None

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

        self.spawn_fruit()

    def spawn_fruit(self):
        self.curr_fruit = np.random.choice(self.fruits)
        self.fruit_start_pos = np.array([np.random.uniform(0, 1.0), np.random.uniform(-1, -0), 0.1])
        self.fruit_velocity = np.array([np.random.uniform(-.5, 2), np.random.uniform(.5, 1), np.random.uniform(3, 5)]) 
        self.fruit_flight_time = 2 * self.fruit_velocity[2] / self.fruit_gravity 
        self.curr_fruit_start = self.t

        # find intercept point
        self.intercept_time = self.fruit_flight_time * 0.75
        self.intercept_pos = self.fruit_start_pos + self.intercept_time * self.fruit_velocity
        self.intercept_pos[2] -= 0.5 * self.fruit_gravity * self.intercept_time**2

        yaw = self.intercept_time
        pitch = 2.0 * self.intercept_time
        roll = 3.0 * self.intercept_time
        self.intercept_Rd = Rotz(yaw) @ Roty(pitch) @ Rotx(roll)

        self.robot_starting_pos = self.r_arm_pos_task.fkin(self.config.q)

    def update_fruit(self):
        dt = self.t - self.curr_fruit_start
        self.fruit_pd = self.fruit_start_pos + dt * self.fruit_velocity
        self.fruit_pd[2] -= 0.5 * self.fruit_gravity * dt**2
        if self.fruit_pd[2] < 0:
            self.spawn_fruit()
            return

        yaw = dt
        pitch = 2.0 * dt
        roll = 3.0 * dt

        self.fruit_Rd = Rotz(yaw) @ Roty(pitch) @ Rotx(roll)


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

        if self.t <= self.prep_time:
            locked_hands_pd, locked_hands_vd = goto(
                self.t, self.prep_time,
                self.task_p0[0], np.zeros((3,))
            )

            qcdot = self.config.ikin_step([locked_hands_pd], [locked_hands_vd], self.dt)
        elif self.t <= self.fruit_time:
            if self.grip_target is None:
                self.grip_target = self.diff_arm_task.fkin(self.config.q)

            self.update_fruit()
            
            # adjust the projected fruitposition to be the target for the wrist by 
            # subtracting the vector to from the wrist to sword tip
            wrist_to_tip = self.intercept_Rd @ np.array([0,0,0.5])
            wrist_pd = self.intercept_pos - wrist_to_tip

            dt = self.t - self.curr_fruit_start
            hit_fruit_pd, hit_fruit_vd = goto(
                dt, self.intercept_time,
                self.robot_starting_pos, wrist_pd
            )
            # ikin to head to position
            qcdot = self.config.ikin_step([self.grip_target, hit_fruit_pd], [np.zeros(3), hit_fruit_vd], self.dt)

        else:
            self.future.set_result("Trajectory has ended")
            return

        qc = self.config.q

        


        ##############################################################
        # Finish by publishing the data (joint and task commands).
        #  qc and qcdot = Joint Commands  as  /joint_states  to view/plot
        #  pd and Rd    = Task pos/orient as  /pose & TF     to view/plot
        #  vd and wd    = Task velocities as  /twist         to      plot
        header = Header(stamp=self.now.to_msg(), frame_id='world')
        self.pubjoint.publish(JointState(
            header=header,
            name=self.all_joints,  # CHANGE WHEN NOT ALL JOINTS
            position=qc.tolist(),
            velocity=qcdot.tolist()))

        for fruit in self.fruits:
            if fruit == self.curr_fruit:
                target_pd = self.fruit_pd
                target_Rd = self.fruit_Rd
            else:
                target_pd = np.array([0.0, 0.0, -10.0])
                target_Rd = Reye()
            self.tffruitbroad.sendTransform(TransformStamped(
                header=header,
                child_frame_id=fruit,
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
