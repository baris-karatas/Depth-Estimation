from Mobile_model import *
import cv2
import numpy as np
from PIL import Image
import matplotlib
import time
model = Model().cuda()
#model=torch.load('/home/blackstone/Depth_estimation/18.pth')
model.load_state_dict(torch.load('/home/blackstone/Depth_estimation/all25.pth'))
#model.eval()
cam = cv2.VideoCapture(0)
#cam = cv2.VideoCapture("video1.MOV")
def _is_pil_image(img):
    return isinstance(img, Image.Image)

def _is_numpy_image(img):
    return isinstance(img, np.ndarray) and (img.ndim in {2, 3})
def to_tensor( pic):
    pic = np.array(pic)
    if not (_is_numpy_image(pic) or _is_pil_image(pic)):
            raise TypeError(  'pic should be PIL Image or ndarray. Got {}'.format(type(pic)))
            
    if isinstance(pic, np.ndarray):
        if pic.ndim==2:
            pic=pic[..., np.newaxis]
            
        img = torch.from_numpy(pic.transpose((2, 0, 1)))

        return img.float().div(255)
def inverse_normalize(tensor, mean, std):
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor
def colorize(value, vmin=2, vmax=1000, cmap='plasma'):
    value = value[0].cpu().detach().numpy().transpose(1, 2, 0)

    # normalize
    #vmin = value.min() if vmin is None else vmin
    #vmax = value.max() if vmax is None else vmax
    
    vmin = value.min()
    vmax = value.max()
    print(vmax)
    if vmin!=vmax:
        value = (value - vmin) / (vmax - vmin) # vmin..vmax
    else:
        # Avoid 0-division
        value = value*0.
    # squeeze last dim if it exists
    #value = value.squeeze(axis=0)


    #cmapper = matplotlib.cm.get_cmap(cmap)
    #value = cmapper(value,bytes=True) # (nxmx4)

    #img = value*255

    return value
def DepthNorm(depth, maxDepth=1000.0): 
    return (depth / maxDepth)*255
def webcam():
    while True:
        check, frame = cam.read()
        frame=cv2.resize(frame,(640,480))
        frame=cv2.flip(frame,1)
        tmp=frame.copy()
        #cv2.imshow("dene",frame)
        #cv2.waitKey(0)
        #frame=np.array(frame)
        frame=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        
        #frame=cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR)

        frame=to_tensor(frame)
        frame=frame.cuda()

        frame=frame.unsqueeze(0)
        start_time=time.time()
        
        out=model(frame)
        end_time=time.time()
        print("elapsed time:",end_time-start_time)
        print("FPS:",1/(end_time-start_time))
        #out=out[0].detach().numpy().transpose(1, 2, 0)
        out=colorize(out)
        #out=DepthNorm(out)
        #input = inverse_normalize(tensor=out, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        #out=out*255
        #out.convertTo(out,cv2.CV_8UC1)
        cv2.imshow("color",tmp)
        cv2.imshow("deneme",out)
        #out=np.ndarray(out,(240,320),np.dtype=unit8)
        key = cv2.waitKey(1)
       
        if key == 27:
            break
        if key==115:
            #out=cv2.cvtColor(out,cv2.COLOR_GRAY2BGR)
            out=np.array(out*255,dtype=np.uint8)
            #print(out)
            #print(out.shape)
            #print(tmp.shape)
            #save=cv2.hconcat([tmp,out])
            cv2.imwrite("depth_mobile.jpg",out)
            cv2.imwrite("color_mobile.jpg",tmp)
            

    cam.release()











if __name__=="__main__":
    webcam()
