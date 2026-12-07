"""Independent PyTorch CPU reference for one real Qwen4 DFlash2 block.

Reads the source BF16 tensors directly from the pinned Basalt section and real
HC/embedding activations emitted by the integration test. No model extraction.
"""
import argparse
import json
import math
import mmap
import struct
from pathlib import Path
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('pack',type=Path);p.add_argument('dump',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
if a.output.exists(): p.error('output already exists')
torch.set_num_threads(8)
raw=a.dump.read_text(); marker='F023C_ORACLE_JSON='
if marker not in raw: raise ValueError('missing real-activation dump')
observed,_=json.JSONDecoder().raw_decode(raw.split(marker,1)[1])
for key,n in [('features',10240),('anchor_embedding',2048),('mask_embedding',2048),('layer_norms',5*8*2048),('first_layer_stages',8*8*2048)]:
    if len(observed[key])!=n: raise ValueError(f'bad {key} shape')
def bf16_bits(seq,shape): return torch.tensor(seq,dtype=torch.uint16).view(torch.bfloat16).reshape(shape)
features=bf16_bits(observed['features'],(1,10240))
anchor=bf16_bits(observed['anchor_embedding'],(1,2048)); mask=bf16_bits(observed['mask_embedding'],(1,2048))
expected=bf16_bits(observed['layer_norms'],(5,8,2048)).float()
expected_stages=bf16_bits(observed['first_layer_stages'],(8,8,2048)).float()
stages=[]
def stage(index,x):
    a=x.float(); ref=expected_stages[index]; diff=a-ref
    rel=float(diff.square().sum().sqrt()/ref.square().sum().sqrt().clamp_min(1e-30))
    stages.append({'stage':index,'relative_l2':rel,'max_abs':float(diff.abs().max())})
base=45359300608
f=a.pack.open('rb'); mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
header_size=struct.unpack_from('<Q',mm,base)[0]
header=json.loads(mm[base+8:base+8+header_size]); data=base+8+header_size

def weight(name):
    d=header[name]
    if d['dtype']!='BF16': raise ValueError('non-BF16 weight')
    start,end=d['data_offsets']; count=math.prod(d['shape'])
    if end-start!=2*count: raise ValueError('invalid tensor')
    return torch.frombuffer(mm,dtype=torch.bfloat16,count=count,offset=data+start).reshape(d['shape'])
def linear(x,name): return F.linear(x.float(),weight(name).float()).to(torch.bfloat16)
def norm(x,name):
    z=x.float(); scale=torch.rsqrt(z.square().mean(dim=-1,keepdim=True)+1e-6)
    return (z*scale*weight(name).float()).to(torch.bfloat16)
def rotary(x,name,positions):
    shape=x.shape; z=x.reshape(shape[0],-1,128).float()
    inv=torch.rsqrt(z.square().mean(dim=-1,keepdim=True)+1e-6)
    z=(z*inv*weight(name).float()).to(torch.bfloat16).float()
    freq=torch.pow(torch.tensor(1e7,dtype=torch.float32),-torch.arange(64,dtype=torch.float32)/64)
    angle=positions.float().reshape(-1,1,1)*freq.reshape(1,1,-1)
    co,si=angle.cos(),angle.sin(); first,second=z[...,:64],z[...,64:]
    return torch.cat((first*co-second*si,second*co+first*si),dim=-1).to(torch.bfloat16)
def conv_prepare(x,prefix):
    delta=linear(x,prefix+'.kernel_projection.weight').reshape(8,2,2,128).float()
    return conv(x,delta,prefix,0),delta
def conv(x,delta,prefix,side):
    base_kernel=weight(prefix+'.base_kernel').float()[side]
    expanded=delta[:,side].repeat_interleave(16,dim=-1)
    coeff=base_kernel.unsqueeze(0)+expanded
    xf=x.float(); out=coeff[:,0]*xf
    out[1:]+=coeff[1:,1]*xf[:-1]
    return out.to(torch.bfloat16)
with torch.inference_mode():
    context=norm(linear(features,'fc.weight'),'hidden_norm.weight')
    residual=torch.cat((anchor,mask.expand(7,-1)),dim=0)
    normalized=norm(residual,'layers.0.input_layernorm.weight')
    stage(0,normalized)
    positions=torch.arange(1,9,dtype=torch.float32); results=[]
    for layer in range(5):
        pfx=f'layers.{layer}.'; att=pfx+'attention_conv'; mlp=pfx+'mlp_conv'
        x,ad=conv_prepare(normalized,att)
        if layer==0: stage(1,x)
        qlinear=linear(x,pfx+'self_attn.q_proj.weight')
        if layer==0: stage(2,qlinear)
        q=rotary(qlinear,pfx+'self_attn.q_norm.weight',positions)
        k=rotary(linear(x,pfx+'self_attn.k_proj.weight'),pfx+'self_attn.k_norm.weight',positions)
        v=linear(x,pfx+'self_attn.v_proj.weight').reshape(8,2,128)
        ck=rotary(linear(context,pfx+'self_attn.k_proj.weight'),pfx+'self_attn.k_norm.weight',torch.tensor([0.]))
        cv=linear(context,pfx+'self_attn.v_proj.weight').reshape(1,2,128)
        keys=torch.cat((ck,k),dim=0).repeat_interleave(8,dim=1).float()
        values=torch.cat((cv,v),dim=0).repeat_interleave(8,dim=1).float()
        scores=torch.einsum('shd,khd->shk',q.float(),keys)/math.sqrt(128)
        causal=torch.arange(9).reshape(1,1,9)<=torch.arange(1,9).reshape(8,1,1)
        probs=scores.masked_fill(~causal,float('-inf')).softmax(dim=-1)
        attention=torch.einsum('shk,khd->shd',probs,values).reshape(8,2048).to(torch.bfloat16)
        if layer==0: stage(3,attention)
        update=conv(linear(attention,pfx+'self_attn.o_proj.weight'),ad,att,1)
        residual=(residual.float()+update.float()).to(torch.bfloat16)
        normalized=norm(residual,pfx+'post_attention_layernorm.weight')
        if layer==0: stage(4,normalized)
        x,md=conv_prepare(normalized,mlp)
        if layer==0: stage(5,x)
        gate=linear(x,pfx+'mlp.gate_proj.weight').float(); up=linear(x,pfx+'mlp.up_proj.weight').float()
        x=(F.silu(gate)*up).to(torch.bfloat16)
        down=linear(x,pfx+'mlp.down_proj.weight')
        if layer==0: stage(6,down)
        update=conv(down,md,mlp,1)
        residual=(residual.float()+update.float()).to(torch.bfloat16)
        next_weight='norm.weight' if layer==4 else f'layers.{layer+1}.input_layernorm.weight'
        normalized=norm(residual,next_weight)
        if layer==0: stage(7,normalized)
        x=normalized.float(); ref=expected[layer]; diff=x-ref
        rel=float(diff.square().sum().sqrt()/ref.square().sum().sqrt().clamp_min(1e-30))
        results.append({'layer':layer,'relative_l2':rel,'max_abs':float(diff.abs().max()),'rms':float(diff.square().mean().sqrt())})
result={'reference':'independent PyTorch CPU FP32 operations with BF16 boundaries','torch':torch.__version__,
        'reference_scope':'one real target prefix, five layer-normalized outputs, no vocabulary logits',
        'predeclared_relative_l2_limit':0.02,'first_layer_stages':stages,'layers':results,'pass':all(x['relative_l2']<=0.02 for x in results)}
a.output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
if not result['pass']: raise SystemExit(1)
