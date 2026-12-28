from probes import *
from timm.layers import resample_abs_pos_embed
sys.path.insert(0,str(work/'traincv_export_lib'))
def main():
    old=get_model('dino')
    net=timm.create_model(WEIGHTS['dino'][0],pretrained=False,img_size=224,num_classes=0).eval()
    state=old.state_dict()
    state['pos_embed']=resample_abs_pos_embed(state['pos_embed'],[16,16])
    net.load_state_dict(state)
    for m in net.modules():
        if hasattr(m,'fused_attn'):m.fused_attn=False
    x=torch.rand(1,3,224,224)
    with torch.no_grad():print('encoder max difference', (net(x)-old(x)).abs().max().item(),flush=True)
    dst=root/'app/assets/dino.onnx'
    torch.onnx.export(net,x,dst.as_posix(),input_names=['photo'],output_names=['cls'],dynamic_axes={'photo':{0:'n'},'cls':{0:'n'}},opset_version=17,dynamo=False)
    print(dst,dst.stat().st_size)
if __name__=='__main__':main()
