#!/usr/bin/env python

import rospy
from geometry_msgs.msg import Twist

def teleop():
    pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
    rospy.init_node('teleop_twist_keyboard')

    while not rospy.is_shutdown():
        twist = Twist()
        key = input("Enter command: ")
        if key == '8':
            twist.linear.x = 1.0
        elif key == '2':
            twist.linear.x = -1.0
        elif key == '4':
            twist.angular.z = 1.0
        elif key == '6':
            twist.angular.z = -1.0
        elif key == '5':
            twist.linear.x = 0.0
            twist.angular.z = 0.0
        else:
            print("Invalid command")

        pub.publish(twist)

if __name__ == '__main__':
    try:
        teleop()
    except rospy.ROSInterruptException:
        pass
