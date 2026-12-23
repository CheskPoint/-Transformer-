import hashlib
import math
from PIL import Image, ImageOps
import torch
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F
from src.transforms import PreprocessSpec

SPEC = PreprocessSpec()
resize = v2.Resize(SPEC.size,antialias=True)


def load(path):
    with Image.open(path) as im:
        return F.to_dtype(F.to_image(resize(ImageOps.exif_transpose(im).convert('RGB'))),torch.float32,scale=True)


def parameters(kind,value,sid,seed):
    if kind.startswith('Occlusion'):
        side = round(224*math.sqrt(value))
        h = hashlib.sha256(f'{seed}:{sid}'.encode()).digest()
        x,y = [int.from_bytes(h[i:i+8],'big')%(225-side) for i in (0,8)]
        return dict(x=x,y=y,side=side,pixels=side**2)
    if kind.startswith('Blur'):
        return dict(kernel=2*math.ceil(3*value)+1)
    return {}


def perturb(x,kind,value,params):
    if kind=='Clean':
        return x
    if kind.startswith('Brightness'):
        return (x*value).clamp(0,1)
    if kind.startswith('Blur'):
        k = params[0]['kernel']
        return F.gaussian_blur(x,[k,k],[float(value)]*2)
    if not kind.startswith('Occlusion'):
        raise ValueError(kind)
    out = x.clone()
    for image,p in zip(out,params,strict=True):
        a,b,n = p['x'],p['y'],p['side']
        image[:,b:b+n,a:a+n] = 0
    return out


def normalize(x):
    return F.normalize(x,list(SPEC.mean),list(SPEC.std))
