import torch
import sys
from torch.autograd import Variable
import numpy as np
from options.train_options import TrainOptions
from Densenet_depth_model.DepthData import *
import time
opt = TrainOptions().parse()  # set CUDA_VISIBLE_DEVICES before import torch
from data.data_loader import CreateDataLoader
from models.models import create_model
from skimage import io
from skimage.transform import resize
import cv2
from torchvision import transforms, utils
from torch.utils.data import Dataset, DataLoader
import pandas as pd
model = create_model(opt)
import torch.nn as nn

input_height = 480
input_width  = 640


test_csv=pd.read_csv('/home/blackstone/Depth_estimation/archive/nyu_data/data/test.csv')
test_csv = test_csv.values.tolist()
test_dataset = DepthDataset(traincsv=test_csv, root_dir='/home/blackstone/Depth_estimation/archive/nyu_data',
                transform=transforms.Compose([ToTensor(is_test=True)]))


test_loader=DataLoader(test_dataset, 1, shuffle=True)


def calculate_accuracy():

    
    counter=0
    average=0
    loss_fn = nn.MSELoss()
    for i, sample_batched in enumerate(test_loader):

        #Prepare sample and target
        image = torch.autograd.Variable(sample_batched['image'].cuda())
        depth = torch.autograd.Variable(sample_batched['depth'].cuda(non_blocking=True))
        with torch.no_grad():
            pred_log_depth = model.netG.forward(image) 
        pred_log_depth = torch.squeeze(pred_log_depth)

        pred_depth = torch.exp(pred_log_depth)
        vmin = pred_depth.min()
        vmax = pred_depth.max()
        pred_depth = (pred_depth - vmin) / (vmax - vmin)
        
        RMSE_loss = torch.sqrt(loss_fn(pred_depth, depth))
       
        pred_depth = pred_depth.data.cpu().numpy()
        pred_depth = pred_depth/np.amax(pred_depth)
        print(depth)
        depth = depth[0].cpu().detach().numpy().transpose(1,2,0)

        cv2.imshow("deneme",pred_depth)
        
        cv2.imshow("color",depth)
        key=cv2.waitKey(0)
        if key==115:
            #out=cv2.cvtColor(out,cv2.COLOR_GRAY2BGR)
            out=np.array(pred_depth*255,dtype=np.uint8)
            tmp=np.array(depth*255,dtype=np.uint8)
            #print(out)
            #print(out.shape)
            #print(tmp.shape)
            #save=cv2.hconcat([tmp,out])
            cv2.imwrite("depth_mobile.jpg",out)
            cv2.imwrite("color_mobile.jpg",tmp)
        average+=RMSE_loss.item()
        counter+=1
    print("average loss:",average/counter)

calculate_accuracy()