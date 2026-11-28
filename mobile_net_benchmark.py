import pandas as pd
import numpy as np
import torch
import os
from PIL import Image
from io import BytesIO
import random
from zipfile import ZipFile
from Densenet_depth_model.DepthData import *
from skimage import io, transform
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils
from sklearn.utils import shuffle
# Ignore warnings
import warnings
warnings.filterwarnings("ignore")
import kornia
import cv2
import matplotlib
import matplotlib.cm
import time
import argparse
import datetime
from Mobile_model import *
import torch
import torch.nn as nn
import torch.nn.utils as utils
import torchvision.utils as vutils    
from tensorboardX import SummaryWriter
import csv


test_csv=pd.read_csv('/home/blackstone/Depth_estimation/archive/nyu_data/data/test.csv')
test_csv = test_csv.values.tolist()
test_dataset = DepthDataset(traincsv=test_csv, root_dir='/home/blackstone/Depth_estimation/archive/nyu_data',
                transform=transforms.Compose([ToTensor(is_test=True)]))

model = Model().cuda()
model.load_state_dict(torch.load('/home/blackstone/Depth_estimation/all25.pth'))
test_loader=DataLoader(test_dataset, 1, shuffle=True)


def calculate_accuracy():

    model.eval()
    counter=0
    average=0
    loss_fn = nn.MSELoss()
    for i, sample_batched in enumerate(test_loader):

        #Prepare sample and target
        image = torch.autograd.Variable(sample_batched['image'].cuda())
        depth = torch.autograd.Variable(sample_batched['depth'].cuda(non_blocking=True))
        output = model(image)
        vmin = output.min()
        vmax = output.max()
        output = (output - vmin) / (vmax - vmin)
        RMSE_loss = torch.sqrt(loss_fn(output, depth))
        depth = depth[0].cpu().detach().numpy().transpose(1,2,0)
        
        out=output[0].cpu().detach().numpy().transpose(1,2,0)
        cv2.imshow("deneme",out)
        
        cv2.imshow("color",depth)
        key=cv2.waitKey(0)
        if key==115:
            out=np.array(out*255,dtype=np.uint8)
            tmp=np.array(depth*255,dtype=np.uint8)
            cv2.imwrite("perf_mobile.jpg",out)
            cv2.imwrite("intel_gt.jpg",tmp)
        average+=RMSE_loss.item()
        counter+=1
    print("average loss:",average/counter)

calculate_accuracy()