#!/usr/bin/env python3
"""AE / VAE / latent-conditioned diffusion benchmark on LIDC 64x64 patches.

All models encode each patch to EXACTLY `--latent-dim` real numbers. Diffusion
is a CONDITIONAL reconstruction model, not the unconditional diffusion baseline.
Full-patch / central-patch / gradient errors, SSIM (optional), per-nodule metrics,
and embeddings are exported for external statistical comparisons.
"""
import argparse, copy, json, math, random, time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class Encoder(nn.Module):
    def __init__(self, width=32, dim=32, vae=False):
        super().__init__()
        self.vae = vae
        layers = []
        c = 1
        for w in (width, 2*width, 4*width, 8*width):
            layers += [nn.Conv2d(c, w, 4, 2, 1), nn.SiLU(),
                       nn.Conv2d(w, w, 3, padding=1), nn.SiLU()]
            c = w
        self.net = nn.Sequential(*layers, nn.Flatten())
        self.mu = nn.Linear(c*4*4, dim)
        if vae:
            self.logvar = nn.Linear(c*4*4, dim)

    def forward(self, x):
        h = self.net(x)
        mean = self.mu(h)
        return (mean, self.logvar(h).clamp(-15, 10)) if self.vae else (mean, None)


class Decoder(nn.Module):
    def __init__(self, width=32, dim=32):
        super().__init__()
        self.width = width
        self.proj = nn.Linear(dim, width*8*4*4)
        layers = []
        c = 8*width
        for w in (4*width, 2*width, width):
            layers += [nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
                       nn.ConvTranspose2d(c, w, 4, 2, 1), nn.SiLU()]
            c = w
        layers += [nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
                   nn.ConvTranspose2d(c, 1, 4, 2, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(self.proj(z).reshape(-1, self.width*8, 4, 4))


class Autoencoder(nn.Module):
    def __init__(self, width, dim, vae=False):
        super().__init__()
        self.vae = vae
        self.encoder = Encoder(width, dim, vae)
        self.decoder = Decoder(width, dim)

    def forward(self, x):
        mu, lv = self.encoder(x)
        z = mu + torch.randn_like(mu) * torch.exp(.5*lv) if self.training and self.vae else mu
        return self.decoder(z), mu, lv


class ConditionalUNet(nn.Module):
    """Small noise-prediction network; only z, timestep, and noisy x are inputs."""
    def __init__(self, dim, width=32):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(dim+32, 4*width), nn.SiLU(),
                                  nn.Linear(4*width, 4*width))
        self.start = nn.Conv2d(1, width, 3, padding=1)
        self.down1 = nn.Conv2d(width, 2*width, 4, 2, 1)
        self.down2 = nn.Conv2d(2*width, 4*width, 4, 2, 1)
        self.mid = nn.Sequential(nn.Conv2d(4*width, 4*width, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(4*width, 4*width, 3, padding=1))
        self.up2 = nn.ConvTranspose2d(4*width, 2*width, 4, 2, 1)
        self.up1 = nn.ConvTranspose2d(2*width, width, 4, 2, 1)
        self.end = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(width, 1, 3, padding=1))
        self.c1 = nn.Linear(4*width, width)
        self.c2 = nn.Linear(4*width, 2*width)
        self.c3 = nn.Linear(4*width, 4*width)

    def forward(self, x, t, z):
        half = 16
        freqs = torch.exp(torch.arange(half, device=x.device) * (-math.log(10000)/(half-1)))
        angle = t.float()[:, None] * freqs[None, :]
        cond = self.cond(torch.cat((z, angle.sin(), angle.cos()), dim=1))
        a = F.silu(self.start(x) + self.c1(cond)[:, :, None, None])
        b = F.silu(self.down1(a) + self.c2(cond)[:, :, None, None])
        c = F.silu(self.down2(b) + self.c3(cond)[:, :, None, None])
        c = F.silu(c + self.mid(c))
        b = F.silu(self.up2(c) + b)
        a = F.silu(self.up1(b) + a)
        return self.end(a)


class LatentDiffusion(nn.Module):
    def __init__(self, width, dim):
        super().__init__()
        self.encoder = Encoder(width, dim)
        self.coarse = Decoder(width, dim)
        self.denoiser = ConditionalUNet(dim, width)


def schedule(T, device):
    # Cosine schedule, with nonzero final signal for stable DDIM computation.
    steps = torch.arange(T+1, device=device, dtype=torch.float32) / T
    a = torch.cos((steps+.008)/(1.008)*math.pi/2).square()
    a = (a/a[0]).clamp(min=1e-5)
    return a[1:]


@torch.no_grad()
def sample_diffusion(model, z, alpha, steps, initial_noise):
    # DDIM eta=0; fixed seeded initial Gaussian is reproducible, not an
    # unbiased deterministic inverse of an observed image.
    T = len(alpha)
    times = np.unique(np.linspace(T-1, 0, min(steps, T)).round().astype(int))[::-1]
    x = initial_noise.clone()
    for j, index in enumerate(times):
        t = torch.full((len(z),), int(index), device=z.device, dtype=torch.long)
        eps = model.denoiser(x, t, z)
        a = alpha[index]
        clean = ((x - (1-a).sqrt()*eps) / a.sqrt()).clamp(-1, 1)
        if j == len(times)-1:
            return (clean+1)/2
        nxt = alpha[times[j+1]]
        x = nxt.sqrt()*clean + (1-nxt).sqrt()*eps
    raise RuntimeError('empty DDIM schedule')


def get_loaders(root, batch):
    images = np.load(root/'nodule_images.npy', mmap_mode='r')
    meta = pd.read_csv(root/'nodule_metadata.csv')
    if images.shape[1:] != (1,64,64) or len(images)!=len(meta):
        raise ValueError('Expected (N,1,64,64) images and matching metadata')
    for name in ('image_index','patient_id','split'):
        if name not in meta: raise ValueError(f'Missing column {name}')
    if meta.image_index.duplicated().any() or set(meta.image_index)!=set(range(len(meta))):
        raise ValueError('image_index must uniquely cover 0,...,N-1')
    if meta.groupby('patient_id').split.nunique().max()>1:
        raise ValueError('Patient leakage detected')
    splits={}
    for name in ('train','val','test'):
        rows=meta[meta.split.eq(name)].sort_values('image_index')
        if rows.empty: raise ValueError(f'Empty split: {name}')
        # memory ~260 MB for 16k patches; simpler and faster than random disk access
        array = np.asarray(images[rows.image_index.to_numpy()]).copy()
        tensor=torch.from_numpy(array.astype('float32', copy=False))
        splits[name]=(DataLoader(TensorDataset(tensor,torch.as_tensor(rows.image_index.to_numpy(),dtype=torch.long)),
                                batch_size=batch,shuffle=(name=='train'),num_workers=0), rows)
        print(f'{name}: {len(rows)} patches, {rows.patient_id.nunique()} patients', flush=True)
    return splits


def make_loss(model, kind, x, beta, alpha):
    if kind in ('ae','vae'):
        rec, mu, lv=model(x)
        mse=F.mse_loss(rec,x)
        kl=(-.5*(1+lv-mu.square()-lv.exp()).sum(1)).mean() if lv is not None else mse.new_zeros(())
        return mse+beta*kl, {'mse':mse.item(), 'kl':kl.item()}
    z,_=model.encoder(x)
    coarse=model.coarse(z)
    coarse_mse=F.mse_loss(coarse,x)
    t=torch.randint(len(alpha),(len(x),),device=x.device)
    noise=torch.randn_like(x)
    # network predicts noise on [-1,1] image scale
    clean=2*x-1
    a=alpha[t,None,None,None]
    xt=a.sqrt()*clean+(1-a).sqrt()*noise
    pred=model.denoiser(xt,t,z)
    noise_mse=F.mse_loss(pred,noise)
    # Coarse reconstruction supervision prevents latent codes being unused.
    loss=noise_mse+coarse_mse
    return loss, {'mse':coarse_mse.item(), 'noise_mse':noise_mse.item()}


@torch.no_grad()
def validate(model,kind,loader,device,beta,alpha,seed):
    model.eval()
    # Fixed validation RNG gives roughly repeatable noise objective across epochs.
    torch.manual_seed(seed)
    totals={}
    n=0
    for x,_ in loader:
        x=x.to(device)
        loss,detail=make_loss(model,kind,x,beta,alpha)
        vals={'loss':loss.item(),**detail}
        for k,v in vals.items(): totals[k]=totals.get(k,0)+v*len(x)
        n+=len(x)
    return {k:v/n for k,v in totals.items()}


def per_image_metrics(x,y):
    diff=x-y
    mse=diff.square().mean((1,2,3))
    mae=diff.abs().mean((1,2,3))
    center=diff[:,:,16:48,16:48].square().mean((1,2,3))
    gx=(x[:,:,:,1:]-x[:,:,:,:-1]); gy=(x[:,:,1:,:]-x[:,:,:-1,:])
    hx=(y[:,:,:,1:]-y[:,:,:,:-1]); hy=(y[:,:,1:,:]-y[:,:,:-1,:])
    edge=.5*((gx-hx).abs().mean((1,2,3))+(gy-hy).abs().mean((1,2,3)))
    return torch.stack((mse,mae,center,edge),dim=1)


@torch.inference_mode()
def final_export(model,kind,splits,device,alpha,args,out):
    model.eval()
    records=[]
    embeddings=[]
    preview=[]
    try:
        from skimage.metrics import structural_similarity as ssim_fn
    except ImportError:
        ssim_fn = None
    for split in ('train','val','test'):
        loader, rows=splits[split]
        for x,ids in loader:
            x=x.to(device)
            z,lv=model.encoder(x)
            embeddings.extend((img_id,z[k].cpu().numpy()) for k,img_id in enumerate(ids.tolist()))
            if split != 'test':
                continue
            if kind=='diffusion':
                # Seed each image by index so results do not depend on batch ordering.
                # Run the expensive denoising passes on whole batches.
                noises=[]
                for img_id in ids.tolist():
                    generator=torch.Generator(device=device).manual_seed(args.seed+int(img_id))
                    noises.append(torch.randn((1,64,64),device=device,generator=generator))
                y=sample_diffusion(model,z,alpha,args.sample_steps,torch.stack(noises))
            else:
                y=model.decoder(z)
            metric=per_image_metrics(x,y).cpu().numpy()
            if ssim_fn is not None:
                xa=x[:,0].cpu().numpy(); ya=y[:,0].cpu().numpy()
                ssim_values=[float(ssim_fn(a,b,data_range=1)) for a,b in zip(xa,ya)]
            else:
                ssim_values=[np.nan]*len(x)
            for k,img_id in enumerate(ids.tolist()):
                records.append({'image_index':img_id,'split':split,'mse':metric[k,0],
                                'mae':metric[k,1],'center_mse':metric[k,2],
                                'gradient_mae':metric[k,3],'ssim':ssim_values[k]})
                if split=='test' and len(preview)<8:
                    preview.append((x[k,0].cpu().numpy(),y[k,0].cpu().numpy()))
    rec=pd.DataFrame(records).sort_values('image_index')
    rec=rec.merge(pd.concat([r for _,r in splits.values()],ignore_index=True),on=['image_index','split'],validate='one_to_one')
    rec.to_csv(out/'per_patch_metrics.csv',index=False)
    lat=pd.DataFrame([dict(image_index=i,**{f'z{j}':float(v) for j,v in enumerate(z)}) for i,z in embeddings])
    full_meta=pd.concat([r for _,r in splits.values()],ignore_index=True)
    lat=lat.merge(full_meta,on='image_index',validate='one_to_one')
    lat.to_csv(out/'all_latents.csv',index=False)
    metrics={'model':kind,'latent_dim':args.latent_dim,'parameters':sum(p.numel() for p in model.parameters()),
             'data':str(args.data),'seed':args.seed, 'test_patches':int((rec.split=='test').sum())}
    test=rec[rec.split.eq('test')]
    for key in ('mse','mae','center_mse','gradient_mae','ssim'):
        metrics[f'test_patch_{key}']=float(test[key].mean())
    if 'nodule_id' in rec:
        nodules=test.groupby('nodule_id')[['mse','mae','center_mse','gradient_mae','ssim']].mean()
        metrics['test_nodules']=len(nodules)
        for key in nodules:
            metrics[f'test_nodule_{key}']=float(nodules[key].mean())
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    if preview:
        fig,axs=plt.subplots(2,len(preview),figsize=(2*len(preview),4))
        for k,(x,y) in enumerate(preview):
            axs[0,k].imshow(x,cmap='gray',vmin=0,vmax=1)
            axs[1,k].imshow(y,cmap='gray',vmin=0,vmax=1)
            axs[0,k].axis('off');axs[1,k].axis('off')
        axs[0,0].set_title('Original',loc='left');axs[1,0].set_title('Reconstruction',loc='left')
        fig.tight_layout();fig.savefig(out/'reconstructions.png',dpi=150);plt.close(fig)
    print(json.dumps(metrics,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('/sfs/weka/scratch/nyr5zq/data_mining/lidc_all_slices'))
    p.add_argument('--type',choices=('ae','vae','diffusion'),required=True)
    p.add_argument('--latent-dim',type=int,required=True)
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--beta',type=float,default=1e-4)
    p.add_argument('--patience',type=int,default=20)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--timesteps',type=int,default=100)
    p.add_argument('--sample-steps',type=int,default=30)
    p.add_argument('--output-root',type=Path,default=None)
    p.add_argument('--smoke-batches',type=int,default=0,help='Training smoke test; skip final export')
    args=p.parse_args()
    if args.latent_dim<1 or args.width<8 or args.epochs<1: p.error('invalid dimensions or epochs')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    outroot=args.output_root or (args.data/'benchmark')
    out=outroot/f'{args.type}_d{args.latent_dim}'
    if out.exists() and (out/'best.pt').exists():
        raise FileExistsError(f'{out} contains existing model; choose different output root')
    out.mkdir(parents=True,exist_ok=True)
    splits=get_loaders(args.data,args.batch_size)
    model=(LatentDiffusion(args.width,args.latent_dim) if args.type=='diffusion' else
           Autoencoder(args.width,args.latent_dim,args.type=='vae')).to(device)
    alpha=schedule(args.timesteps,device)
    print(f'{args.type} d={args.latent_dim}, params={sum(p.numel() for p in model.parameters()):,}, device={device}',flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    best=math.inf;stale=0;history=[];start=time.time()
    for epoch in range(1,args.epochs+1):
        model.train();train_total=0;n=0
        for bi,(x,_) in enumerate(splits['train'][0]):
            if args.smoke_batches and bi>=args.smoke_batches: break
            x=x.to(device);opt.zero_grad(set_to_none=True)
            loss,info=make_loss(model,args.type,x,args.beta,alpha)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            train_total+=loss.item()*len(x);n+=len(x)
        val=validate(model,args.type,splits['val'][0],device,args.beta,alpha,args.seed)
        row={'epoch':epoch,'train_loss':train_total/n,**{'val_'+k:v for k,v in val.items()}}
        history.append(row)
        print(f"Epoch {epoch:03d}: train {row['train_loss']:.5f} val {val['loss']:.5f} {val}",flush=True)
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        if val['loss']<best-1e-6:
            best=val['loss'];stale=0
            torch.save({'model':model.state_dict(),'args':vars(args),'epoch':epoch},out/'best.pt')
        else:
            stale+=1
            if stale>=args.patience:break
    if args.smoke_batches:
        print('Smoke training complete; no test evaluation was performed');return
    ckpt=torch.load(out/'best.pt',map_location=device,weights_only=False)
    model.load_state_dict(ckpt['model'])
    print(f"Selected epoch {ckpt['epoch']} after {time.time()-start:.1f}s",flush=True)
    final_export(model,args.type,splits,device,alpha,args,out)
    mpath=out/'metrics.json'
    metric=json.loads(mpath.read_text())
    metric['selected_epoch']=int(ckpt['epoch'])
    metric['training_seconds']=round(time.time()-start,2)
    mpath.write_text(json.dumps(metric,indent=2)+'\n')

if __name__=='__main__':main()
