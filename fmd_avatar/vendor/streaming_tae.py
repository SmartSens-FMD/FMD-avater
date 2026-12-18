"""Wan2.2 Super TAE decoder with persistent causal state and batched frames.

Input is normalized B,48,T,H,W directly. Reference encoding stays with Wan VAE.
Only the first three raw RGB outputs of a new stream are trimmed.
"""
import torch
from .taehv import taehv as upstream

class StatefulTAEDecoder:
    def __init__(self, model, channels_last=False, use_cuda_graph=False):
        if model.latent_channels!=48 or model.patch_size!=2 or model.t_upscale!=4:
            raise ValueError('Expected Wan2.2 Super normalized latent space')
        self.model=model
        self.channels_last=channels_last
        self.use_cuda_graph=use_cuda_graph
        self._graphs={}
        self._graph_stream=None
        self.reset()
        if channels_last:self.model.decoder.to(memory_format=torch.channels_last)

    def enable_cuda_graph(self, enabled=True):
        self.use_cuda_graph=bool(enabled)
        if not self.use_cuda_graph:
            self._graphs.clear()

    def reset(self):
        self.memory={}
        self.trim_remaining=self.model.frames_to_trim
        self.latents_seen=0
        self.geometry=None

    def _forward_decoder_graph(self, x, batch, memory_bufs):
        if self.channels_last:x=x.contiguous(memory_format=torch.channels_last)
        for index,block in enumerate(self.model.decoder):
            if isinstance(block,(upstream.MemBlock,upstream.SuperMemBlock)):
                _,c,h,w=x.shape
                temporal=x.view(batch,-1,c,h,w)
                past=torch.empty_like(x)
                past_frames=past.view_as(temporal)
                past_frames[:,0].copy_(memory_bufs[index])
                if temporal.shape[1]>1:past_frames[:,1:].copy_(temporal[:,:-1])
                memory_bufs[index].copy_(temporal[:,-1])
                x=block(x,past)
            elif isinstance(block,upstream.TPool):
                raise ValueError('Temporal pooling is not supported in this decoder')
            else:x=block(x)
            if self.channels_last:x=x.contiguous(memory_format=torch.channels_last)
        rgb=x.reshape(batch,-1,*x.shape[1:])
        return self.model.postprocess_output_frames(rgb).transpose(1,2)

    def _decode_via_graph(self, value, batch, frames, height, width):
        key=(batch,frames,height,width,value.dtype)
        entry=self._graphs.get(key)
        if entry is None:
            if self._graph_stream is None:
                self._graph_stream=torch.cuda.Stream(device=value.device)
            static_x=value.reshape(batch*frames,48,height,width).clone()
            static_mem={i:t.clone() for i,t in self.memory.items()}
            # Preserve exact caller memory around warmup + capture.
            saved_mem={i:t.clone() for i,t in self.memory.items()}
            prev=torch.cuda.current_stream(value.device)
            self._graph_stream.wait_stream(prev)
            with torch.cuda.stream(self._graph_stream):
                for _ in range(2):
                    for i,t in saved_mem.items():static_mem[i].copy_(t)
                    _ = self._forward_decoder_graph(static_x, batch, static_mem)
                torch.cuda.synchronize(value.device)
                for i,t in saved_mem.items():static_mem[i].copy_(t)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self._graph_stream):
                    static_out=self._forward_decoder_graph(static_x, batch, static_mem)
            prev.wait_stream(self._graph_stream)
            torch.cuda.synchronize(value.device)
            entry=dict(graph=graph,x=static_x,mem=static_mem,out=static_out)
            self._graphs[key]=entry
            # Copy true pre-call state back before actual replay below.
            for i,t in saved_mem.items():entry['mem'][i].copy_(t)
        else:
            entry['x'].copy_(value.reshape(batch*frames,48,height,width))
            for i,t in self.memory.items():entry['mem'][i].copy_(t)
        entry['graph'].replay()
        for i,t in entry['mem'].items():
            self.memory[i].copy_(t)
        self.latents_seen+=frames
        return entry['out'].clone()

    @torch.inference_mode()
    def decode(self, latent):
        if latent.ndim!=5 or latent.shape[1]!=48 or latent.shape[2]<1:
            raise ValueError('Expected normalized B,48,T,H,W')
        weight=next(self.model.decoder.parameters())
        value=latent.to(device=weight.device,dtype=weight.dtype).transpose(1,2)
        batch,frames,channels,height,width=value.shape
        geometry=(batch,height,width)
        if self.geometry is not None and self.geometry!=geometry:
            raise ValueError('Reset decoder before changing spatial geometry or batch')
        self.geometry=geometry
        if (self.use_cuda_graph and weight.device.type=='cuda'
                and self.latents_seen>0 and self.trim_remaining==0 and self.memory):
            return self._decode_via_graph(value,batch,frames,height,width)
        x=value.reshape(batch*frames,channels,height,width)
        if self.channels_last:x=x.contiguous(memory_format=torch.channels_last)
        for index,block in enumerate(self.model.decoder):
            if isinstance(block,(upstream.MemBlock,upstream.SuperMemBlock)):
                _,c,h,w=x.shape
                temporal=x.view(batch,-1,c,h,w)
                past=torch.empty_like(x)
                past_frames=past.view_as(temporal)
                if index not in self.memory:past_frames[:,0].zero_()
                else:past_frames[:,0].copy_(self.memory[index])
                if temporal.shape[1]>1:past_frames[:,1:].copy_(temporal[:,:-1])
                # Clone the final block INPUT so retained state does not pin
                # an entire multi-frame allocation or alias caller tensors.
                self.memory[index]=temporal[:,-1].clone()
                x=block(x,past)
            elif isinstance(block,upstream.TPool):
                raise ValueError('Temporal pooling is not supported in this decoder')
            else:x=block(x)
            if self.channels_last:x=x.contiguous(memory_format=torch.channels_last)
        rgb=x.reshape(batch,-1,*x.shape[1:])
        rgb=self.model.postprocess_output_frames(rgb)
        trim=min(self.trim_remaining,rgb.shape[1])
        self.trim_remaining-=trim
        self.latents_seen+=frames
        return rgb[:,trim:].transpose(1,2)

    def snapshot(self,device='cpu'):
        return dict(format='taew22-stream-v1',geometry=self.geometry,
            trim_remaining=self.trim_remaining,latents_seen=self.latents_seen,
            dtype=str(next(self.model.decoder.parameters()).dtype),
            memory={index:value.to(device=device,copy=True) for index,value in self.memory.items()})

    def restore(self,state):
        weight=next(self.model.decoder.parameters())
        if state.get('format')!='taew22-stream-v1' or state['dtype']!=str(weight.dtype):
            raise ValueError('Incompatible TAE streaming state')
        expected={i for i,b in enumerate(self.model.decoder)
                  if isinstance(b,(upstream.MemBlock,upstream.SuperMemBlock))}
        if state['latents_seen'] and set(state['memory'])!=expected:
            raise ValueError('Missing temporal block states')
        self.geometry=tuple(state['geometry']) if state['geometry'] is not None else None
        self.trim_remaining=state['trim_remaining'];self.latents_seen=state['latents_seen']
        self.memory={i:t.to(device=weight.device,dtype=weight.dtype,copy=True) for i,t in state['memory'].items()}


def load_tae(checkpoint,device='cpu',dtype=torch.float32):
    with torch.random.fork_rng(devices=[]):
        model=upstream.TAEHV(checkpoint,arch_name='taew2_2_super')
    return model.to(device=device,dtype=dtype).eval().requires_grad_(False)
