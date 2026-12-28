"""Adapt only the grid of the FP32 COCO segmentation model to a landscape input."""
import onnx, numpy as np, hashlib
from pathlib import Path
from onnx.numpy_helper import to_array,from_array
root=Path(__file__).resolve().parent
src=root/'assets/segment.onnx'
assert hashlib.sha256(src.read_bytes()).hexdigest()=='dcbabbdc3d9ef9d52d0fd0178d2fcc9558a18d59257001da4c474e841385203b'
m=onnx.load(src)
h,w=320,448
anchors=[];strides=[]
for s in (8,16,32):
    yy,xx=np.mgrid[:h//s,:w//s]
    anchors.append(np.stack([xx.ravel(),yy.ravel()])+0.5)
    strides.extend([s]*xx.size)
for node in m.graph.node:
    if node.op_type=='Constant':
        t=node.attribute[0].t
        if list(t.dims)==[1,2,8400]:t.CopyFrom(from_array(np.hstack(anchors)[None].astype('f')))
        elif list(t.dims)==[1,8400]:t.CopyFrom(from_array(np.float32([strides])))
for v,shape in zip([m.graph.input[0],*m.graph.output],[(3,h,w),(116,len(strides)),(32,h//4,w//4)]):
    for d,k in zip(v.type.tensor_type.shape.dim[1:],shape):d.dim_value=k
del m.graph.value_info[:]
onnx.checker.check_model(m)
onnx.save(m,root/'assets/landscape.onnx')

