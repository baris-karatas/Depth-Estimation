import torch
import sys
from torch.autograd import Variable
import numpy as np
from options.train_options import TrainOptions

import time
opt = TrainOptions().parse()  # set CUDA_VISIBLE_DEVICES before import torch
from data.data_loader import CreateDataLoader
from models.models import create_model
from skimage import io
from skimage.transform import resize
import cv2

model = create_model(opt)


input_height = 480
input_width  = 640



def video():
    cap=cv2.VideoCapture(0)
    if  not cap.isOpened():
        print("cannot open webcam")
        return 
    fps=0
    counter=1
    while True:
        _,image=cap.read()
        image=cv2.resize(image,(input_width,input_height))
        img=np.float32(image)/255
    #img = np.float32(io.imread(img_path))/255.0
        img = resize(img, (input_height, input_width), order = 1)
        input_img =  torch.from_numpy( np.transpose(img, (2,0,1)) ).contiguous().float()
        input_img = input_img.unsqueeze(0)

        input_images = Variable(input_img.cuda() )
        start_time=time.time()
        with torch.no_grad():
    
            pred_log_depth = model.netG.forward(input_images) 
        end_time=time.time()
        pred_log_depth = torch.squeeze(pred_log_depth)

        pred_depth = torch.exp(pred_log_depth)

        # visualize prediction using inverse depth, so that we don't need sky segmentation (if you want to use RGB map for visualization, \
        # you have to run semantic segmentation to mask the sky first since the depth of sky is random from CNN)
        #pred_inv_depth = 1/pred_depth
        pred_depth = pred_depth.data.cpu().numpy()
        # you might also use percentile for better visualization
        
        pred_depth = pred_depth/np.amax(pred_depth)
        cv2.imshow("deneme",pred_depth)
        cv2.imshow("color",image)
        fps=1/(end_time-start_time)
        
        print("elapsed time:",end_time-start_time)
        print("FPS:",fps)
        k=cv2.waitKey(1)
        if k==113:
            break
video()
        