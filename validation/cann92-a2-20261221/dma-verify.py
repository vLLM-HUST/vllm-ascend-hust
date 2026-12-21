import ast, numpy as np, torch, torch_npu
from pathlib import Path
path = Path("vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/cpu_npu.py")
nodes = [n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name in ("_pitched_load_runs","_submit_pitched_loads")]
assert len(nodes)==2
w=_SPLIT_PAGE_BYTES=262144
exec(compile(ast.Module(nodes,[]), 'checked', 'exec'))
r=np.random.default_rng(7991)
ok=0
for k in range(1200):
 n=int(r.integers(2,120));size=n*int(r.integers(1,12))
 s=(np.arange(size)+(r.random(size)<0.05).cumsum()+50)*w
 d=(np.arange(size)+(r.random(size)<0.1).cumsum()+50)*2*w
 z=np.full(size,w)
 if k%7==0:z[-1]=w-1
 runs=_pitched_load_runs(s,d,z,n)
 if not runs:continue
 assert k%7
 rebuilt=[(src+i*w,dst+i*w*2) for dst,src,rows in runs for i in range(rows)]
 assert rebuilt==list(zip(s,d))
 ok+=1
print("random coverage",ok,1200-ok)
torch.npu.set_device(0)
src=torch.randint(0,256,(260,w),dtype=torch.uint8,pin_memory=True)
dst=torch.full((520,w),119,dtype=torch.uint8,device="npu")
stream=torch.npu.Stream()
idx=np.r_[0:20,21:112,115:260]
assert len(idx)==256
s=src.data_ptr()+idx*w
d=dst.data_ptr()+idx*2*w
runs=_pitched_load_runs(s,d,np.full(256,w),64)
torch.npu.synchronize()
with torch.npu.stream(stream):
 _submit_pitched_loads(runs,stream)
stream.synchronize()
cpu=torch.full((520,w),119,dtype=torch.uint8)
cpu[idx*2]=src[idx]
assert torch.equal(cpu,dst.cpu())
print("DMA verified all bytes including gaps",len(runs),cpu.numel())
