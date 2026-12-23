import torch
from torch import nn
from torch.nn import functional as F

class MHSA(nn.Module):
    def __init__(self,d=192,heads=3):
        super().__init__(); assert d%heads==0; self.h=heads; self.dk=d//heads; self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d)
    def forward(self,x):
        b,n,d=x.shape; q,k,v=self.qkv(x).reshape(b,n,3,self.h,self.dk).permute(2,0,3,1,4).unbind(0)
        a=(q@k.transpose(-2,-1)/self.dk**.5).softmax(-1)
        return self.proj((a@v).transpose(1,2).reshape(b,n,d)),a

def aggregate(p,parents,nc):
    return p.new_zeros((len(p),nc)).scatter_add(1,parents.expand(len(p),-1),p)

def probabilities(f,c,parents,nc,mode,tf=1.,tc=1.):
    if mode=='hier':
        # p(f)=p(parent(f))*p(f|parent(f)); exact parent marginals
        q=(c/tc).softmax(1); logits=f/tf
        cond=torch.zeros_like(logits)
        for j in range(nc):
            mask=parents==j; cond[:,mask]=logits[:,mask].softmax(1)
        return cond*q[:,parents],q
    p=(f/tf).softmax(1)
    return p, aggregate(p,parents,nc) if c is None else (c/tc).softmax(1)

class Grocery(nn.Module):
    def __init__(self,arch,mode,parents,nc,unfreeze=2,pretrained=True):
        super().__init__(); self.mode=mode; self.arch=arch; self.nc=nc; self.unfreeze=unfreeze
        self.register_buffer('parents',torch.tensor(parents,dtype=torch.long))
        if arch=='deit':
            import timm
            self.backbone=timm.create_model('deit_tiny_patch16_224.fb_in1k',pretrained=pretrained,num_classes=0)
            d=self.backbone.num_features
        elif arch=='resnet':
            from torchvision.models import resnet18,ResNet18_Weights
            self.backbone=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None); d=self.backbone.fc.in_features; self.backbone.fc=nn.Identity()
        else: raise ValueError(arch)
        self.fine=nn.Linear(d,len(parents)); self.coarse=nn.Linear(d,nc) if mode!='flat' else None
        self.open_layers=[]
        for p in self.backbone.parameters(): p.requires_grad=False
        if unfreeze:
            if arch=='deit': self.open_layers=list(self.backbone.blocks[-unfreeze:])+[self.backbone.norm]
            else: self.open_layers=[getattr(self.backbone,'layer'+str(i)) for i in range(5-unfreeze,5)]
            for layer in self.open_layers:
                for p in layer.parameters(): p.requires_grad=True
    def train(self,mode=True):
        super().train(mode); self.backbone.eval()
        if mode:
            for layer in self.open_layers: layer.train()
        return self
    def forward(self,x):
        h=self.backbone(x); return self.fine(h),self.coarse(h) if self.coarse is not None else None
    def loss(self,f,c,y,z):
        if self.mode=='hier':
            # global fine CE regularizes across parents; hierarchical NLL trains conditional classification
            p,_=probabilities(f,c,self.parents,self.nc,self.mode)
            return F.nll_loss(p.clamp_min(1e-12).log(),y)+.5*F.cross_entropy(f,y)
        loss=F.cross_entropy(f,y)
        if c is not None: loss=loss+.5*F.cross_entropy(c,z)
        return loss
    def probs(self,f,c,tf=1.,tc=1.): return probabilities(f,c,self.parents,self.nc,self.mode,tf,tc)

def decide(p,q,parents,tf,tc):
    # coarse first; fine candidate must agree with global top fine and coarse parent
    pf,fi=p.max(1); pc,ci=q.max(1)
    fine=(pf>=tf)&(pc>=tc)&(parents[fi]==ci); coarse=(pc>=tc)&~fine
    state=torch.zeros_like(fi); state[coarse]=1; state[fine]=2
    return state,fi,ci,pf,pc
