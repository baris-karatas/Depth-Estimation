import torch
import sys
from torch.autograd import Variable
import numpy as np
from options.train_options import TrainOptions
import os

opt = TrainOptions().parse()  # set CUDA_VISIBLE_DEVICES before import torch
from data.data_loader import CreateDataLoader
from models.models import create_model
from skimage import io
from skimage.transform import resize
import cv2
import csv
from PIL import Image
import numpy as np
import requests
import torch
import cv2
from transformers import DPTForDepthEstimation, DPTFeatureExtractor

model = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas", low_cpu_mem_usage=True)
feature_extractor = DPTFeatureExtractor.from_pretrained("Intel/dpt-hybrid-midas")

input_height = 480
input_width  = 640

video_path="self.webm"
train_path="custom_data"

video_step=3
url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

class data_generator():
    def __init__(self,video_name,train_file_path):
        #self.model = create_model(opt)
        self.create_directories(video_name,train_file_path)
        self.start_generate(video_name,train_file_path)
    def inference(self,frame):
        frame=cv2.resize(frame,(input_width,input_height))
        #image=image[0:240,0:480]
        
        inputs = feature_extractor(images=frame, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image.size[::-1],
            mode="bicubic",
            align_corners=False,
        )
        
        output = prediction.squeeze().cpu().numpy()
        
        #formatted = (output * 255 / np.max(output)).astype("uint8")
        
        
        
        output = output/np.amax(output)
        output=1-output
        cv2.imshow("depth",output)
        cv2.imshow("color",frame)
        
        return output


    def start_generate(self,video_name,train_file_path):
        cap = cv2.VideoCapture(video_name)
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
            if ret==False:
                break
            if counter%video_step==0:
                depth=self.inference(frame)
                depth=np.array(depth*255,dtype=np.uint8)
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
                k=cv2.waitKey(1)
                if k==113:
                    break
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

