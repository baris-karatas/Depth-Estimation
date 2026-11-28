from Mobile_model import *
import cv2
import numpy as np
from PIL import Image
import matplotlib
import rospy
from sensor_msgs.msg import Image
import math
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion, quaternion_from_euler
import time
from agent import Agent
from geometry_msgs.msg import Twist
from threading import Thread
from env import Environment
from multiprocessing import Process
from gazebo_msgs.msg import ModelState 
from gazebo_msgs.srv import SetModelState
import random


RL_Agent_PATH="path"
DEPTH_PATH='/home/blackstone/Depth_estimation/custom0.pth'
target_x=0.5
target_y=0

scan_height=100
scan_size=10


class Depth_RL_Control:
    def __init__(self,RL_Agent_PATH,DEPTH_PATH):

        
        

        self.rgb_iamge=np.zeros((480,640,3),dtype=np.uint8)
        self.depth_image=np.zeros((480,640,1),dtype=np.uint8)
        self.crop=np.zeros((10,360,1),dtype=np.float32)
        self.render=np.zeros((480,640,3),dtype=np.uint8)
        self.model=Model().cuda()
        self.agent=Agent(model_path="/home/blackstone/Depth_estimation/actor_td3_ep151000")


        self.model.load_state_dict(torch.load(DEPTH_PATH))
        rospy.init_node('control_node', anonymous=True)
        self.rgb_subscriber = rospy.Subscriber('/camera/rgb/image_raw', Image, self.rgb_callback,queue_size=1)
        self.vel_pub=rospy.Publisher('/cmd_vel',Twist,queue_size=5)
        self.move_cmd = Twist()
        odom_sub=rospy.Subscriber('/odom',Odometry,self.odometry_cb)
        self.state_msg = ModelState()
        self.bridge = CvBridge()
        self.visualise=Environment()
        self.scan_list=[]*360
        self.stop=True
        self.shut_down=False
        
        self.t1=Thread(target=self.main_loop())
        self.t1.start()
        

    def odometry_cb(self,data):
        pose = data.pose.pose
        
        oriantation=pose.orientation
        self.position=pose.position
        #print(position)
        orientation_list = [oriantation.x, oriantation.y, oriantation.z, oriantation.w]
        (roll, pitch, yaw) = euler_from_quaternion (orientation_list)
        #self.yaw=

        target_angle=np.rad2deg(np.arctan2((target_x-self.position.x),(target_y-self.position.y)))
        if target_angle<0:
            target_angle+=360
        
        self.yaw=-np.rad2deg(yaw)+90
        if self.yaw<0:
            self.yaw+=360
        target_angle=target_angle-self.yaw
        if target_angle<0:
            target_angle+=360
        self.target_angle=target_angle


    def rgb_callback(self, rgb_msg):
        # Convert ROS Image message to OpenCV format
        rgb_image = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')    
        self.rgb_iamge=cv2.resize(rgb_image,(640,480))
        
    def convert_rgb_to_scan(self):
        frame=cv2.cvtColor(self.rgb_iamge,cv2.COLOR_BGR2GRAY)
        frame=self.to_tensor(frame)
        frame=frame.cuda()
        frame=frame.unsqueeze(0)
        out=self.model(frame)
        out=out[0].cpu().detach().numpy().transpose(1, 2, 0)
        vmin = out.min()
        vmax = out.max()
        out = (out - vmin) / (vmax - vmin)
        self.depth_image=out
        crop=self.depth_image[(scan_height-int(scan_size/2)):(scan_height+int(scan_size/2)),0:359]
        avg_min=np.average(self.depth_image[239])
        #20 cm offset
        
        #vmin = crop.min()
        #vmax = crop.max()
        #vmax-=0.3
        #crop = (crop - avg_min) / (vmax - avg_min)
        #crop = cv2.GaussianBlur(crop,(5,5),cv2.BORDER_DEFAULT)
        #crop=np.clip(crop, 0.2, 1, out=None)
        crop=(crop/avg_min)*0.15
        crop/=0.7
        crop=np.clip(crop, 0.0, 1, out=None)
        self.crop=crop
        self.scan_list=cv2.resize(self.crop,(360,1))
        self.scan_list=self.scan_list[0].tolist()
    def select_target(self):
        
        while True:
            target_x=random.random()*4-2
            target_y=random.random()*4-2
            dist=np.sqrt(target_x**2+target_y**2)
            if dist<2.82:
                flag=True
                for i in range(-1,2,1):
                    for j in range (-1,2,1):
                        obsticle_dist=np.sqrt((target_x-i)**2+(target_y-j)**2)
                        if obsticle_dist<0.3:
                            flag=False
                            break
                        
                if flag:
                    break
        print("random target_x:",target_x)
        print("random target_y:",target_y)
        return target_x,target_y
    def respawm_robot(self):
        self.state_msg.model_name = 'turtlebot3_waffle_pi'
        target_x,target_y=self.select_target()
        self.state_msg.pose.position.x = target_x
        self.state_msg.pose.position.y = target_y
        self.state_msg.pose.position.z = 0.2
        rospy.wait_for_service('/gazebo/set_model_state')
        try:
            set_state = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)
            resp = set_state( self.state_msg )
        except rospy.ServiceException:
            print("Service call failed:")

    def test_mode(self):
        ##### potential targets
        succes=0
        global target_x,target_y
        
        for i in range (100):
            self.stop=False
            target_x,target_y=self.select_target()
            state=self.go_target(i,succes,target_x,target_y)
            if state:
                succes+=1
            else:
                self.respawm_robot()
                #respawm robot 
            if self.shut_down:
                break  
         

    def go_target(self,attempt,succes,tar_x,tar_y):
        start_time=time.time()
        state=False
        while self.stop==False:
            self.visualize()
            self.convert_rgb_to_scan()
            target_orien=[0]*128
            idx=int((self.target_angle/360)*128)
            target_orien[idx]=1
            distance=[np.sqrt((tar_x-self.position.x)**2+(tar_y-self.position.y)**2)]
            
            input = self.scan_list + target_orien + distance
            action= self.agent.get_action(input)
            linear, angular = action
            
            angular=angular*2-1
            self.move_cmd.angular.z=-angular*0.35
            self.move_cmd.linear.x=linear*0.15
            self.vel_pub.publish(self.move_cmd)
            
            drive_time=time.time()
            duration=-start_time+drive_time
            print("attemt:{} succes:{} degree: {}/{} linear: {:.4f} angular: {:.4f} duration:{}".format(attempt,succes,self.target_angle, idx, linear, angular,duration))
            if distance[0]<0.25:
                self.stop=True
                state=True
                print("goal has been reached succesfully")
            elif duration>60:
                print("timeout...")
                self.stop=True
            if self.shut_down:
                break
        for i in range (10):
            self.move_cmd.linear.x=0
            self.move_cmd.angular.z=0
            self.vel_pub.publish(self.move_cmd)
        return state
    def main_loop(self):
        global target_y,target_x
        while self.shut_down==False:
            self.visualize()
            
            start_time=time.time()

            while self.stop==False:
                #inference
                #self.convert_depth_to_scan()
                self.convert_rgb_to_scan()
                self.visualize()
                laser = [1] * 360
                target_orien=[0]*128
                idx=int((self.target_angle/360)*128)
                target_orien[idx]=1
                distance=[np.sqrt((target_x-self.position.x)**2+(target_y-self.position.y)**2)]
                #dist = [1.0]
                input = self.scan_list + target_orien + distance
                action= self.agent.get_action(input)
                linear, angular = action
                angular=angular*2-1
                self.move_cmd.angular.z=-angular*0.3
                self.move_cmd.linear.x=linear*0.15
                self.vel_pub.publish(self.move_cmd)
                
                drive_time=time.time()
                duration=-start_time+drive_time
                print("degree: {}/{} linear: {:.4f} angular: {:.4f} duration:{}".format(self.target_angle, idx, linear, angular,duration))
                
                if distance[0]<0.2:
                    self.stop=True
                    
                    print("goal has been reached succesfully")
                time.sleep(0.08)
                self.visualize()
            for i in range (10):
                self.move_cmd.linear.x=0
                self.move_cmd.angular.z=0
                self.vel_pub.publish(self.move_cmd)
            
            time.sleep(0.05)
    def stop_car(self):

        for i in range (10):
            self.move_cmd.linear.x=0
            self.move_cmd.angular.z=0
            self.vel_pub.publish(self.move_cmd)

    def to_tensor(self, pic):
        pic = np.array(pic)
                
        if isinstance(pic, np.ndarray):
            if pic.ndim==2:
                pic=pic[..., np.newaxis]
                
            img = torch.from_numpy(pic.transpose((2, 0, 1)))

            return img.float().div(255)
    
    def visualize(self):
        global target_x,target_y
        cv2.imshow("depth",self.depth_image)
        cv2.imshow("rgb",self.rgb_iamge)
        cv2.imshow("crop",self.crop)
        cv2.imshow("render",self.render)
        t=cv2.waitKey(1)
       
        if t==113:
            self.shut_down=True
            self.stop=True
        if t==13:
            self.stop=False
            
        if t==105:
            target_x=float(input("please enter target_x: "))
            target_y=float(input("please enter target_y:"))
        if t==32:
            # stop the navigation
            self.stop=True
        if t==116:
            self.test_mode()
            #start test mode
def go_target():
        while tmp.stop==False:
            #inference
            #self.convert_depth_to_scan()
            tmp.convert_rgb_to_scan()
            
            laser = [0.90] * 360
            target_orien=[0]*128
            target_orien[int((tmp.target_angle/360)*128)]=1
            distance=[np.sqrt((target_x-tmp.position.x)**2+(target_y-tmp.position.y)**2)]
            
            input = tmp.scan_list + target_orien + distance
            
            
            action = tmp.agent.get_action(input)
            linear, angular = action
            tmp.move_cmd.angular.z=angular*0.5
            tmp.move_cmd.linear.x=linear*0.5+0.1
            tmp.vel_pub.publish(tmp.move_cmd)
            print("degree: {}/{} linear: {:.4f} angular: {:.4f}".format(tmp.target_angle, 128, linear, angular))
            if distance[0]<0.5:
                tmp.stop=True
                print("goal has been reached succesfully")
            time.sleep(0.1)
        for i in range (10):
            tmp.move_cmd.linear.x=0
            tmp.move_cmd.angular.z=0
            tmp.vel_pub.publish(tmp.move_cmd)

tmp=Depth_RL_Control(RL_Agent_PATH,DEPTH_PATH)




tmp.t1.join()


   
            