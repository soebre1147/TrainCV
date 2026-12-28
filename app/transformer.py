"""DINOv2-S/14 frozen cab representation at 224 px."""
import numpy as np
from segment import network,ROOT
ASSETS=ROOT/'assets'
def encode(net,x):
    x=x.astype(np.float32)/255
    x-=np.float32([.485,.456,.406])
    x/=np.float32([.229,.224,.225])
    return net.run(['cls'],{'photo':np.ascontiguousarray(x.transpose(0,3,1,2))})[0]
class DINO:
    def __init__(self):
        self.encoder=network(ASSETS/'dino.onnx',4)
        self.params=dict(np.load(ASSETS/'dino_heads.npz'))
    def __call__(self,rgb):
        return heads(self.params,encode(self.encoder,rgb[None]))[0]
def heads(a,x):
    z=(x-a['mean'])/a['std']
    linear=z@a['W'].T+a['b']
    h=z@a['Wh'].T+a['bh']
    h=h/(1+np.exp(-h))
    leaf=h@a['Wl'].T+a['bl']
    family=h@a['Wf'].T+a['bf']
    return np.stack((linear*a['t'][0],leaf*a['t'][1]+.3*family[:,a['groups']]*a['t'][2]),1)
