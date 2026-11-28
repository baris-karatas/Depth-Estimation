import torch
import sys
from torch.autograd import Variable
import numpy as np

import os
from skimage import io
from skimage.transform import resize
import cv2
import csv


input_height = 480
input_width  = 640

video_path="gazebo_color2.avi"
video_path_depth="gazebo_depth2.avi"
train_path="custom_data"

video_step=3


class data_generator():
    def __init__(self,video_name,train_file_path):
        
        self.create_directories(video_name,train_file_path)
        self.start_generate(video_name,train_file_path)
    def inference(self,image):
        image=cv2.resize(image,(input_width,input_height))
        #image=image[0:240,0:480]
        
        img=np.float32(image)/255
        input_img =  torch.from_numpy( np.transpose(img, (2,0,1)) ).contiguous().float()
        input_img = input_img.unsqueeze(0)

        input_images = Variable(input_img.cuda() )
        pred_log_depth = self.model.netG.forward(input_images) 
        pred_log_depth = torch.squeeze(pred_log_depth)
        pred_depth = torch.exp(pred_log_depth)
        #pred_inv_depth = 1/pred_depth
        pred_depth = pred_depth.data.cpu().numpy()
        
        cv2.imshow("color",image)
        
        pred_depth = pred_depth/np.amax(pred_depth)
        
        
        return pred_depth


    def start_generate(self,video_name,train_file_path):
        cap = cv2.VideoCapture(video_name)
        cap_depth=cv2.VideoCapture(video_path_depth)
        if (cap.isOpened()== False):
            print("video cannot opened")
            return



        counter=0
        save_num=0
        video_file,_=video_name.split('.')
        tmp_train_list=[]
        with open(train_file_path+'/custom_train.csv', 'r') as f:
            csvFile = csv.reader(f)
            for line in csvFile:
                tmp_train_list.append(line)

        # open file and save list
        f = open(train_file_path+'/custom_train.csv', 'w')
        writer = csv.writer(f)
        writer.writerows(tmp_train_list)


        while(cap.isOpened()):
            ret, frame = cap.read()
            ret1,depth=cap_depth.read()
            if ret==False:
                break
            if counter%video_step==0:
                #depth=self.inference(frame)
                #depth=np.array(depth*255,dtype=np.uint8)
                colorize="/color_{count}.png".format(count=save_num)
                depth_str="/depth_{count}.png".format(count=save_num)
                print(colorize)
                print(depth_str)
                cv2.imwrite(train_file_path+"/"+video_file+colorize,frame)
                cv2.imwrite(train_file_path+"/"+video_file+depth_str,depth)
                
                cv2.imshow("depth",depth)
                
                tmp=["data/nyu2_train/"+video_file+colorize,"data/nyu2_train/"+video_file+depth_str]
                writer.writerow(tmp)
                #print(tmp)
                save_num+=1
                k=cv2.waitKey(0)
                if k==113:
                    break
                if k==115:
                    tmp=np.array(depth*255,dtype=np.uint8)
                    cv2.imwrite("gazebo_depth.jpg",tmp)
                    cv2.imwrite("gazebo_color.jpg",frame)
                ## inverence
            counter+=1
        f.close()

    def create_directories(self,video_name,train_file_path):
        filename,_=video_name.split('.')
        path = os.path.join(train_file_path,filename)
        try:
            os.mkdir(path)
        except OSError as error:  
            print(filename+"video file already exist continue...") 
        list=os.listdir(train_path)
        if "custom_train.csv" not in list:
            f = open(train_file_path+'/custom_train.csv', 'w')
            f.close()
            print("csv file generated")
            #with open(train_file_path+'/custom_train.csv', 'w',) as csvfile:
        else:
            print("csv file already exist")




if  __name__=="__main__":
    tmp=data_generator(video_name=video_path,train_file_path=train_path)
