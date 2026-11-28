from PIL import Image
import numpy as np
import requests
import torch
import cv2
from transformers import DPTForDepthEstimation, DPTFeatureExtractor
import time
model = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas", low_cpu_mem_usage=True)
feature_extractor = DPTFeatureExtractor.from_pretrained("Intel/dpt-hybrid-midas")

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)
cam = cv2.VideoCapture(0)
#cam=cv2.VideoCapture("video1.MOV")
def webcam():
    fps=0
    counter=1
    while True:
        check, frame = cam.read()
        frame=cv2.resize(frame,(640,480))
        tmp=frame.copy()
        inputs = feature_extractor(images=frame, return_tensors="pt")

        #cv2.imshow("dene",frame)
        #cv2.waitKey(0)
        frame=np.array(frame)
        start_time=time.time()
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth

        # interpolate to original size
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image.size[::-1],
            mode="bicubic",
            align_corners=False,
        )
        end_time=time.time()
        #frame=cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)
        
        output = prediction.squeeze().cpu().numpy()
        formatted = (output * 255 / np.max(output)).astype("uint8")
       
        #out=out[0].detach().numpy().transpose(1, 2, 0)
       
        #out=DepthNorm(out)
        #input = inverse_normalize(tensor=out, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        #out=out*255
        #out.convertTo(out,cv2.CV_8UC1)
        cv2.imshow("color",tmp)
        cv2.imshow("deneme",formatted)
        print("elapsed time:",end_time-start_time)
        fps+=1/(end_time-start_time)
        
        print("FPS:",fps/counter)
        counter+=1
        #out=np.ndarray(out,(240,320),np.dtype=unit8)
        key = cv2.waitKey(1)
      
        if key == 27:
            break
        if key==115:
            #tmp=cv2.resize(tmp,(320,240))
            out=cv2.cvtColor(formatted,cv2.COLOR_GRAY2BGR)
            #print(out)
            #print(out.shape)
            #print(tmp.shape)
            #save=cv2.hconcat([tmp,out])
            cv2.imwrite("depth.jpg",out)
            cv2.imwrite("color.jpg",tmp)
# prepare image for the model
inputs = feature_extractor(images=image, return_tensors="pt")
webcam()
with torch.no_grad():
    outputs = model(**inputs)
    predicted_depth = outputs.predicted_depth

# interpolate to original size
prediction = torch.nn.functional.interpolate(
    predicted_depth.unsqueeze(1),
    size=image.size[::-1],
    mode="bicubic",
    align_corners=False,
)

# visualize the prediction
output = prediction.squeeze().cpu().numpy()
formatted = (output * 255 / np.max(output)).astype("uint8")
depth = Image.fromarray(formatted)
depth.show()
