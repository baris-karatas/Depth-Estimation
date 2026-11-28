#!/usr/bin/env python

import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import math
class ZEDCameraSubscriber:
    def __init__(self):
        rospy.init_node('zed_camera_subscriber', anonymous=True)

        # Initialize CvBridge
        self.bridge = CvBridge()
        self.rgb_iamge=np.zeros((480,640,3),dtype=np.uint8)
        self.depth_iamge=np.zeros((480,640,3),dtype=np.uint8)
        # Subscribe to RGB and depth image topics
        self.rgb_subscriber = rospy.Subscriber('/zed2/left/image_rect_color', Image, self.rgb_callback)
        self.depth_subscriber = rospy.Subscriber('/zed2/depth/depth_registered', Image, self.depth_callback)

    def rgb_callback(self, rgb_msg):
        # Convert ROS Image message to OpenCV format
        rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        self.rgb_iamge=cv2.resize(rgb_image,(640,480))
        
        # Display or process the RGB image as needed
       

    def depth_callback(self, depth_msg):
        # Convert ROS Image message to OpenCV format
        depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
        max=0
        min=30
        
        for i in range(0,depth_image.shape[0]-1):
            for j in (0,depth_image.shape[1]-1):
                if not math.isnan(depth_image[i][j]):
                    if max<depth_image[i][j]:
                        max=depth_image[i][j]
                    if min>depth_image[i][j]:
                        min=depth_image[i][j]
        counter=0
        for i in range(0,depth_image.shape[0]-1):
            for j in (0,depth_image.shape[1]-1):
                if math.isnan(depth_image[i][j]):
                    #print(depth_image[i][j])
                    depth_image[i][j]=7
            
                    #print(depth_image[i][j])
        max+=3
        min=min-0.3
        depth_image= (depth_image - min) / (max - min)
        depth_image[np.isnan(depth_image)] = 1
        depth_image=np.array(depth_image*255,dtype=np.uint8)

        self.depth_iamge=cv2.resize(depth_image,(640,480))
        

        # Display or process the depth image as needed
       

    def run(self):
        rospy.spin()

if __name__ == '__main__':
    try:
        zed_subscriber = ZEDCameraSubscriber()
        
        frame_width = int(640) 
        frame_height = int(480) 
   
        size = (frame_width, frame_height) 
        result_depth = cv2.VideoWriter('gazebo_depth2.avi',  
                         cv2.VideoWriter_fourcc(*'XVID'), 
                         15, (frame_width,frame_height),0) 
        result_color = cv2.VideoWriter('gazebo_color2.avi',  
                         cv2.VideoWriter_fourcc(*'MJPG'), 
                         15, size) 
        while True:
            #cv2.circle(zed_subscriber.depth_iamge,(640,360),2,(0,0,0),2)
            
            cv2.imshow("rgb",zed_subscriber.rgb_iamge)
            cv2.imshow("depth",zed_subscriber.depth_iamge)
            t=cv2.waitKey(1)
            result_depth.write(zed_subscriber.depth_iamge)
            result_color.write(zed_subscriber.rgb_iamge)
            #print(t)
            if t==113:
                break
            
                #start_save
                
        result_depth.release()
        result_color.release()

    except rospy.ROSInterruptException:
        pass
