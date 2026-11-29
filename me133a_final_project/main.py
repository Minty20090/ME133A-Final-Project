import rclpy
import numpy as np
import tf2_ros

from math import pi, sin, cos, acos, atan2, sqrt, fmod, exp

from asyncio import Future

from me133a_final_project.configuration import Configuration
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

        self.all_joints = (
                self.l_arm_joints + self.r_arm_joints + self.l_leg_joints + self.r_leg_joints +
                ["back_bkx", "back_bky", "back_bkz"]
        )

        # joint_count = 0
        self.l_arm_chain = KinematicChain(self, "pelvis", "l_hand", self.l_arm_joints)
        # self.l_arm_task = Task.from_kin_chain(self.l_arm_chain, slice(joint_count, (joint_count := joint_count + len(self.l_arm_joints))))
        self.r_arm_chain = KinematicChain(self, "pelvis", "sword", self.r_arm_joints)
        # self.r_arm_task = Task.from_kin_chain(self.l_arm_chain, slice(joint_count, (joint_count := joint_count + len(self.r_arm_joints))))
        self.l_leg_chain = KinematicChain(self, "pelvis", "l_foot", self.l_leg_joints)
        # self.l_leg_task = Task.from_kin_chain(self.l_leg_chain, slice(joint_count, (joint_count := joint_count + len(self.l_leg_joints))))
        self.r_leg_chain = KinematicChain(self, "pelvis", "r_foot", self.r_leg_joints)
        # self.r_leg_task = Task.from_kin_chain(self.r_leg_chain, slice(joint_count, (joint_count := joint_count + len(self.r_leg_joints))))

        # self.all_joints = [
        #     "back_bkx", "back_bky", "back_bkz",
        #     "l_arm_elx", "l_arm_ely", "l_arm_shx", "l_arm_shz",
        #     "l_arm_wrx", "l_arm_wry", "l_arm_wry2",
        #     "l_leg_akx", "l_leg_aky", "l_leg_hpx", "l_leg_hpy",
        #     "l_leg_hpz", "l_leg_kny", "neck_ry",
        #     "r_arm_elx", "r_arm_ely", "r_arm_shx", "r_arm_shz",
        #     "r_arm_wrx", "r_arm_wry", "r_arm_wry2",
        #     "r_leg_akx", "r_leg_aky", "r_leg_hpx", "r_leg_hpy",
        #     "r_leg_hpz", "r_leg_kny",
        # ]

        # Derived tasks
        self.diff_arm_task = self.r_arm_task - self.l_arm_task
        self.mean_arm_task = (self.r_arm_task + self.l_arm_task) / 2

        self.tasks = [self.diff_arm_task]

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
            s, s_dot = goto(self.t, self.prep_time, 0, 1)
            locked_hands_p = pinter(self.task_p0[0][0], np.zeros((3,)), s)
            locked_hands_r = Rinter(self.task_p0[0][1], np.eye(3), s)
            locked_hands_v = vinter(self.task_p0[0][0], np.zeros((3,)), s_dot)
            locked_hands_w = winter(self.task_p0[0][1], np.eye(3), s_dot)

            locked_hands_pd = (locked_hands_p, locked_hands_r)
            locked_hands_vd = (locked_hands_v, locked_hands_w)

            qcdot = self.config.ikin_step([locked_hands_pd], [locked_hands_vd], self.dt)
        else:
            self.future.set_result("Trajectory has ended")
            return

        # temp zeros for all joints
        qc = self.config.q
        # qcdot = np.zeros(len(self.all_joints))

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
