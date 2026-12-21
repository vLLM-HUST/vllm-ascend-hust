import time, statistics, numpy as np, torch, torch_npu, json
from vllm_ascend import vllm_ascend_C
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu import _pitched_load_runs,_submit_pitched_loads,DIRECTION_H2D
torch.manual_seed(7991)
torch.npu.set_device(0)
stream=torch.npu.Stream()
w=256*1024
def test(rows,n_tensors):
    n=rows*n_tensors
    src=torch.randint(0,256,(n,w),dtype=torch.uint8,pin_memory=True)
    dst=torch.empty((2*n,w),dtype=torch.uint8,device='npu')
    a=(torch.arange(n,dtype=torch.int64)*w+src.data_ptr()).pin_memory()
    b=(torch.arange(n,dtype=torch.int64)*2*w+dst.data_ptr()).pin_memory()
    size=torch.full((n,),w,dtype=torch.int64,pin_memory=True)
    expected=torch.full((2*n,w),73,dtype=torch.uint8)
    expected[::2]=src
    x,y,z=a.numpy(),b.numpy(),size.numpy()
    assert src.is_pinned() and len(_pitched_load_runs(x,y,z,rows))==n_tensors
    def trial(new,verify=False):
        dst.fill_(73)
        torch.npu.synchronize()
        t=time.perf_counter()
        runs=_pitched_load_runs(x,y,z,rows) if new else ()
        with torch.npu.stream(stream):
            if runs:_submit_pitched_loads(runs,stream)
            else:torch.ops._C_ascend.swap_blocks_batch(a,b,size,DIRECTION_H2D)
        stream.synchronize()
        ms=(time.perf_counter()-t)*1000
        if verify:assert torch.equal(expected,dst.cpu())
        return round(ms,4)
    trial(False,True);trial(True,True)
    data=[[],[]]
    for j in range(10):
        for k in [j%2,1-j%2]:data[k].append(trial(bool(k),j==9))
    print(json.dumps(dict(rows=rows,groups=n_tensors,MiB=n//4,raw_ms=data,median_ms=[statistics.median(d) for d in data],checked_bytes=expected.numel())),flush=True)
for dims in [(32,64),(78,56),(128,56),(4,512)]:test(*dims)
