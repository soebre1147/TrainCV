"""A common 14 x 14 feature grid. Signed CAM sums to the logit minus the bias."""
from features import *
sys.path.insert(0,str(ROOT.parents[1]/'work/traincv_export_lib'))
class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=getnet()
        data=np.load(ROOT/'assets/heads.npz')
        self.register_buffer('W',torch.from_numpy(data['weight']))
        self.register_buffer('B',torch.from_numpy(data['bias']))
    def forward(self,x):
        layers=maps(self.net,x)
        # Exact twofold replication preserves global mean for the 7x7 levels.
        features=torch.cat([layers[0],*(f.interpolate(v,scale_factor=2.,mode='nearest') for v in layers[1:])],dim=1)
        signed=torch.stack([f.conv2d(features[j:j+1],self.W[j,:,:,None,None])[0] for j in (0,1)])/196.
        return signed.sum((2,3))+self.B,signed
if __name__=='__main__':
    torch.set_num_threads(4)
    model=Expert().eval()
    x=input_tensor(blend(np.load(CACHE/'val_views.npy',mmap_mode='r')[12].copy()))
    with torch.no_grad():
        z,heat=model(x)
        assert np.allclose(z.numpy(),np.load(CACHE/'val_heads.npy')[:,12],atol=.0002)
        print(z.argmax(1),heat.shape)
        torch.onnx.export(model,x,ROOT/'assets/experts.onnx',input_names=['photo'],output_names=['logits','signed'],
                          opset_version=17,dynamo=False)
    print('Saved',flush=True)

