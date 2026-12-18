import tiktoken,random,numpy as np,torch,keyword,argparse,json,time,matplotlib.pyplot as plt
from datasets import load_dataset
from dataclasses import dataclass
import torch.nn as nn, torch.nn.functional as F,math
from pathlib import Path
from contextlib import nullcontext
from dataclasses import asdict



DEVICE="cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR=Path("results")
PLOTS_DIR=Path("plots")
DATA_DIR=Path("data")
EOT=50256
enc=tiktoken.get_encoding('gpt2')

def collect_tokens(dataset_id,text_key,target_tokens=5_000_000,raw_dump=None):
    
    ds=load_dataset(dataset_id,split='train',streaming=True)
    docs_toks,raw_samples,total=[],[],0

    for row in ds:
        txt=row[text_key]
        if not txt or len(txt)<50:
            continue
        ids=enc.encode_ordinary(txt)+[EOT]
        docs_toks.append(ids)
        if raw_dump and len(raw_samples)<500:
            raw_samples.append(txt)
        total+=len(ids)
        if total>=target_tokens:
            break

    if raw_dump:
        with open(raw_dump,"w",encoding="utf-8") as f:
            f.write("\n\n<|DOC|>\n\n".join(raw_samples))

    return docs_toks

PY_KW=set(keyword.kwlist)
def tag_token(tok_str : str) -> int:
    if tok_str.strip()=="": return 0
    if all(not c.isalnum() for c in tok_str.strip()): return 1
    if any(c.isdigit() for c in tok_str):return 2
    if tok_str.strip() in PY_KW: return 3
    return 4

def prepare_data():

    prose_docs=collect_tokens("roneneldan/TinyStories","text",raw_dump=DATA_DIR/"tinystories_samples.txt")
    code_docs=collect_tokens("Nan-Do/code-search-net-python","code",raw_dump=DATA_DIR/"python_sample.txt")
    
    all_docs=[(0,d) for d in prose_docs] + [(1,d) for d in code_docs]
    random.Random(42).shuffle(all_docs)
    
    split_idx=int(len(all_docs)*0.95)
    train_docs=all_docs[:split_idx]
    val_docs=all_docs[split_idx:]

    train_ids=np.array([tid for _,doc in train_docs for tid in doc],dtype=np.uint16)
    val_ids=np.array([tid for _,doc in val_docs for tid in doc],dtype=np.uint16)
    train_ids.tofile(DATA_DIR/"train.bin")
    val_ids.tofile(DATA_DIR/"val.bin")


    probe_toks,probe_doms,probe_cats=[],[],[]
    for domain,doc in val_docs:
        for tid in doc:
            probe_toks.append(tid)
            probe_doms.append(domain)
            probe_cats.append(tag_token(enc.decode([tid])))

        if len(probe_toks)>=50000:
            break

    torch.save({"tokens": torch.tensor(probe_toks,dtype=torch.long),
                "domains": torch.tensor(probe_doms,dtype=torch.long),
                "cats": torch.tensor(probe_cats,dtype=torch.long)}, DATA_DIR/"probe.pt")


def get_batch(split,B,T,device,data_frac=1.0):
    arr=np.memmap(DATA_DIR/f"{split}.bin",dtype=np.uint16,mode="r")
    max_idx=int(len(arr)*data_frac)-T-1
    ix=torch.randint(0,max_idx,(B,))
    x=torch.stack([torch.from_numpy(arr[i:i+T].astype(np.int64)) for i in ix])
    y=torch.stack([torch.from_numpy(arr[i+1:i+1+T].astype(np.int64))for i in ix])
    return x.to(device),y.to(device)

def test_stage_0():
    train=np.memmap(DATA_DIR/"train.bin",dtype=np.uint16,mode="r")
    val=np.memmap(DATA_DIR/"val.bin",dtype=np.uint16,mode="r")
    probe=torch.load(DATA_DIR/"probe.pt",weights_only=True)

    print(f"train tokens: {len(train):,} | val tokens: {len(val):,}")
    assert len(train)>8_000_000, "train.bin too small!"
    assert len(val)>400_000, "val.bin too small!"

    counts=probe["cats"].bincount(minlength=5)
    print("probe category counts [space,punct,digit,py_kw,word]:",counts.tolist())
    assert(counts>100).all(), "Some category has <=100 tokens!"

    print("\n--- Sample decode (first 200 tokens) ---")
    print(enc.decode(train[:200].tolist()))

    print("\n[PASS] Stage 0 verified")


@dataclass
class ModelConfig:
    vocab_size: int=50304
    block_size: int=256
    n_layer: int=4
    n_head: int=4
    d_model: int=256
    d_ff: int=512
    use_moe: bool=False
    d_ff_expert: int=256
    num_routed: int=8
    top_k: int=2
    num_shared: int=0
    balance_mode: str="switch_aux"
    aux_alpha:float =0.01
    z_alpha: float=1e-3
    capacity_factor: float|None=None
    routing_mode:str ="token"
    bias_gamma: float=1e-3
    unbalanced_init_expert0:bool=False
    force_single_expert:bool=False

class RMSNorm(nn.Module):
    def __init__(self,d_model:int,eps:float=1e-6):
        super().__init__()
        self.eps=eps
        self.weight=nn.Parameter(torch.ones(d_model))

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        x_f=x.float()
        normed=x_f* torch.rsqrt(x_f.pow(2).mean(-1,keepdim=True)+self.eps)
        return normed.type_as(x)*self.weight

class RoPE(nn.Module):
    def __init__(self,head_dim:int,max_seq_len: int=512, theta: float=10000.0):
        super().__init__()
        inv_freq = 1.0/(theta**(torch.arange(0,head_dim,2).float()/head_dim))
        t=torch.arange(max_seq_len).float()
        freqs=torch.outer(t,inv_freq)
        emb=torch.cat([freqs,freqs],dim=-1)
        self.register_buffer("cos",emb.cos()[None,None,:,:],persistent=False)
        self.register_buffer("sin",emb.sin()[None,None,:,:],persistent=False)

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        T=x.size(2)
        x1,x2=x.chunk(2,dim=-1)
        rot=torch.cat([-x2,x1],dim=-1)
        return (x*self.cos[:,:,:T,:] + rot*self.sin[:,:,:T,:]).type_as(x)

class CausalSelfAttention(nn.Module):
    def __init__(self,cfg:ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head==0
        self.n_head=cfg.n_head
        self.head_dim=cfg.d_model//cfg.n_head
        self.qkv=nn.Linear(cfg.d_model,3*cfg.d_model,bias=False)
        self.o_proj=nn.Linear(cfg.d_model,cfg.d_model,bias=False)
        self.o_proj._residual_scale=True
        self.rope=RoPE(self.head_dim,max_seq_len=cfg.block_size)

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        B,T,D=x.shape
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        q=q.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        k=k.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        v=v.view(B,T,self.n_head,self.head_dim).transpose(1,2)
        q,k=self.rope(q),self.rope(k)
        out=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        out=out.transpose(1,2).contiguous().view(B,T,D)
        return self.o_proj(out)

class SwiGLUFFN(nn.Module):
    def __init__(self,d_model:int,d_ff:int):
        super().__init__()
        self.w_gate=nn.Linear(d_model,d_ff,bias=False)
        self.w_up=nn.Linear(d_model,d_ff,bias=False) 
        self.w_down=nn.Linear(d_ff,d_model,bias=False)
        self.w_down._residual_scale=True

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x))*self.w_up(x))

class DenseFFN(nn.Module):
    def __init__(self,d_model:int, d_ff:int):
        super().__init__()
        self.ffn=SwiGLUFFN(d_model,d_ff)

    def forward(self,x:torch.Tensor):
        zero=x.new_zeros(())
        return self.ffn(x),zero,zero,{}

class MoELayer(nn.Module):
    def __init__(self,cfg:ModelConfig):
        super().__init__()
        self.cfg=cfg
        self.num_routed=cfg.num_routed
        self.top_k=cfg.top_k
        self.router=nn.Linear(cfg.d_model,cfg.num_routed,bias=False)
        self.experts=nn.ModuleList([SwiGLUFFN(cfg.d_model,cfg.d_ff_expert) for _ in range(cfg.num_routed)])
        self.shared_experts=nn.ModuleList([SwiGLUFFN(cfg.d_model,cfg.d_ff_expert) for _ in range(cfg.num_shared)])
        self.register_buffer("expert_bias",torch.zeros(cfg.num_routed),persistent=False)
        if cfg.unbalanced_init_expert0:
            init_b=torch.zeros(cfg.num_routed)
            init_b[0]=2.0
            self.rigged_bias=nn.Parameter(init_b)
        else:
            self.rigged_bias=None


    def forward(self,x:torch.Tensor):
        B,T,D=x.shape
        x_flat=x.reshape(-1,D)
        N_tok=x_flat.size(0)

        with torch.amp.autocast("cuda",enabled=False):
            if self.cfg.routing_mode =="sequence":
                seq_x=x.float().mean(dim=1)
                seq_logits=self.router(seq_x)
                logits=seq_logits.unsqueeze(1).expand(B,T,-1).reshape(N_tok,-1)
            else:
                logits=self.router(x_flat.float())
            if self.rigged_bias is not None:
                logits=logits + self.rigged_bias.float()
            probs=F.softmax(logits,dim=-1)
            entropy=-(probs*(probs+1e-9).log()).sum(dim=-1).mean()


        if self.cfg.balance_mode =="deepseek_aux_free":
            sel_scores=probs+self.expert_bias.float()
            _,topk_idx=torch.topk(sel_scores,k=self.top_k,dim=-1)
            topk_vals=probs.gather(-1,topk_idx)

        else:
            topk_vals,topk_idx=torch.topk(probs,k=self.top_k,dim=-1)

        if self.top_k>1:
            weights=topk_vals/(topk_vals.sum(dim=-1,keepdim=True)+1e-9)
        else:
            weights=topk_vals


        if self.cfg.force_single_expert:
            topk_idx=torch.zeros_like(topk_idx)
            weights=torch.full_like(weights,1.0/self.top_k)

        if not self.training:
            self.last_topk_idx=topk_idx.detach().cpu()

        capacity=None
        if self.cfg.capacity_factor is not None:
            capacity=max(1,math.ceil(self.cfg.capacity_factor*(N_tok*self.top_k)/self.num_routed))

        out=torch.zeros_like(x_flat)
        dropped_slots=0
        total_slots=N_tok*self.top_k

        for e in range(self.num_routed):
            tok_idx,k_pos=torch.where(topk_idx==e)
            if tok_idx.numel()==0:
                continue
            if capacity is not None and tok_idx.numel()>capacity:
                dropped_slots+=tok_idx.numel()-capacity
                tok_idx=tok_idx[:capacity]
                k_pos=k_pos[:capacity]

            expert_out=self.experts[e](x_flat[tok_idx])
            w=weights[tok_idx,k_pos].unsqueeze(-1).to(expert_out.dtype)
            out.index_add_(0,tok_idx,(expert_out*w).to(out.dtype))

        drop_rate=dropped_slots/total_slots

        for sh_exp in self.shared_experts:
            out=out+sh_exp(x_flat).type_as(out)

        with torch.no_grad():
            counts=torch.bincount(topk_idx.reshape(-1),minlength=self.num_routed).float()
            imbalance_cv=(counts.std()/(counts.mean()+1e-9)).item()
            max_to_mean=(counts.max()/(counts.mean()+1e-9)).item()
            max_logit=logits.detach().abs().max().item()
            if self.training and self.cfg.balance_mode=="deepseek_aux_free":
                avg_load=(N_tok*self.top_k)/self.num_routed
                load_err=avg_load - counts

                self.expert_bias.add_(self.cfg.bias_gamma*torch.sign(load_err))


        aux_loss=x.new_zeros(())
        z_loss=x.new_zeros(())
        if self.cfg.balance_mode=="switch_aux" and self.cfg.aux_alpha>0:
            f_i=counts/(N_tok*self.top_k)
            P_i=probs.mean(dim=0)
            aux_loss=self.cfg.aux_alpha * self.num_routed * torch.sum(f_i*P_i)

        if self.cfg.z_alpha>0:
            z_loss=self.cfg.z_alpha * (torch.logsumexp(logits,dim=-1)**2).mean()

        stats={
            "counts":counts.cpu(),
            "entropy":entropy.item(),
            "imbalance_cv":imbalance_cv,
            "max_to_mean":max_to_mean,
            "max_logit":max_logit,
            "drop_rate":drop_rate
        }

        return out.view(B,T,D),aux_loss,z_loss,stats


class TransformerBlock(nn.Module):
    def __init__(self,cfg:ModelConfig):
        super().__init__()
        self.norm1=RMSNorm(cfg.d_model)
        self.attn=CausalSelfAttention(cfg)
        self.norm2=RMSNorm(cfg.d_model)
        if cfg.use_moe:
            self.ffn=MoELayer(cfg)
        else:
            self.ffn=DenseFFN(cfg.d_model,cfg.d_ff)

    def forward(self,x:torch.Tensor):
        x=x+self.attn(self.norm1(x))
        ffn_out,aux_loss,z_loss,stats=self.ffn(self.norm2(x))
        x=x+ffn_out
        return x,aux_loss,z_loss,stats

class MiniLM(nn.Module):
    def __init__(self,cfg:ModelConfig):
        super().__init__()
        self.cfg=cfg
        self.wte=nn.Embedding(cfg.vocab_size,cfg.d_model)
        self.blocks=nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f=RMSNorm(cfg.d_model)
        self.lm_head=nn.Linear(cfg.d_model,cfg.vocab_size,bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight=self.wte.weight

    def _init_weights(self,m:nn.Module):
        if isinstance(m,nn.Linear):
            std=0.02
            if getattr(m,"_residual_scale",False) :
                std=0.02/math.sqrt(2*self.cfg.n_layer)
            nn.init.normal_(m.weight,mean=0.0,std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m,nn.Embedding):
            nn.init.normal_(m.weight,mean=0.0,std=0.02)


    def forward(self, idx:torch.Tensor, targets:torch.Tensor|None=None):
        x=self.wte(idx)
        total_aux=x.new_zeros(())
        total_z=x.new_zeros(())
        layer_stats=[]

        for block in self.blocks:
            x,aux_l,z_l,stats=block(x)
            total_aux=total_aux + aux_l
            total_z=total_z+z_l
            if stats:
                layer_stats.append(stats)

        logits=self.lm_head(self.norm_f(x))
        ce_loss=None
        if targets is not None:
            ce_loss=F.cross_entropy(logits.view(-1,logits.size(-1)),targets.view(-1))

        return logits,ce_loss,total_aux,total_z,layer_stats


def account_model(model:MiniLM,cfg:ModelConfig,B:int=32,T:int=256) -> dict:
    total_params=sum(p.numel() for p in model.parameters())
    
    if cfg.use_moe:
        d_ff_active=(cfg.num_shared+cfg.top_k)*cfg.d_ff_expert
        router_params_per_layer=cfg.d_model*cfg.num_routed
        inactive_experts=cfg.num_routed-cfg.top_k
        inactive_params=cfg.n_layer*inactive_experts*(3*cfg.d_model*cfg.d_ff_expert)
    else:
        d_ff_active=cfg.d_ff
        router_params_per_layer=0
        inactive_params=0


    active_ffn_params_per_layer=3*cfg.d_model*d_ff_active + router_params_per_layer
    active_params=total_params-inactive_params
    active_fwd_flops_per_token=2*active_params
    train_flops_per_step=6*active_params*B*T

    info={
        "total_params": total_params,
        "active_params": active_params,
        "active_ffn_params_per_layer":active_ffn_params_per_layer,
        "active_fwd_flops_per_token": active_fwd_flops_per_token,
        "train_flops_per_step":train_flops_per_step,
    }

    print(
        f"[Accounting] Total: {total_params/1e6:.2f}M | Active: {active_params/1e6:.2f}M |" 
        f"FFN Active/Layer: {active_ffn_params_per_layer:,} |"
        f"Fwd FLOPs/tok: {active_fwd_flops_per_token/1e6:.2f}M |"
        f"Step FLOPs: {train_flops_per_step/1e9:.2f}G"
    )

    return info

def get_lr(step:int,total_steps:int,max_lr:float=1e-3,min_lr:float=1e-4,warmup:int=100) -> float:
    warmup=min(warmup,max(1,total_steps//10))
    if step<warmup:
        return max_lr*(step+1)/warmup
    progress=(step-warmup)/max(1,total_steps-warmup)
    return min_lr+ 0.5*(max_lr-min_lr)*(1.0+math.cos(math.pi*progress))

@torch.no_grad()
def eval_val_loss(model:MiniLM,B:int, T: int, device:str, n_batches:int=20) -> float:
    model.eval()
    use_cuda=(device=="cuda")

    if use_cuda:
        ctx=torch.amp.autocast("cuda",dtype=torch.bfloat16)
    else:
        ctx=nullcontext()

    losses=[]
    for _ in range(n_batches):
        x,y=get_batch("val",B,T,device)
        with ctx:
            _,ce_loss,_,_,_=model(x,y)
        losses.append(ce_loss.item())
    model.train()
    return float(np.mean(losses))

def train_experiment(
        cfg:ModelConfig,
        name:str,
        steps:int=2000,
        B:int=32,
        T:int=256,
        lr:float=1e-3,
        data_frac:float=1.0,
        eval_every:int=100,
        save_ckpt: bool=False,
        seed: int=42,
):
    RESULTS_DIR.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    if DEVICE=="cuda":
        torch.cuda.manual_seed(seed)

    model=MiniLM(cfg).to(DEVICE)
    acct=account_model(model,cfg,B=B,T=T)

    params=[p for p in model.parameters() if p.requires_grad]
    decay_params=[p for p in params if p.dim()>=2]
    nodecay_params=[p for p in params if p.dim()<2]
    optimizer=torch.optim.AdamW(
        [{"params":decay_params, "weight_decay":0.1},
         {"params":nodecay_params,"weight_decay":0.0}],
         lr=lr,betas=(0.9,0.95)
    )

    use_cuda=(DEVICE=="cuda")
    ctx=torch.amp.autocast("cuda",dtype=torch.bfloat16) if use_cuda else nullcontext()

    history=[]
    model.train()

    for step in range(1,steps+1):
        cur_lr=get_lr(step-1,steps,max_lr=lr,min_lr=lr*0.1,warmup=100)
        for pg in optimizer.param_groups:
            pg["lr"]=cur_lr

        x,y=get_batch("train",B,T,DEVICE,data_frac=data_frac)

        if use_cuda:
            torch.cuda.synchronize()

        t0=time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with ctx:
            _,ce_loss,total_aux,total_z,layer_stats=model(x,y)
            loss=ce_loss+total_aux+total_z

        loss.backward()
        grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).item()
        optimizer.step()

        if use_cuda:
            torch.cuda.synchronize()

        dt=time.perf_counter()-t0
        tok_per_sec=(B*T)/max(dt,1e-9)

        if step==1 or step%eval_every==0 or step==steps:
            val_loss=eval_val_loss(model,B,T,DEVICE,n_batches=20)
            entry={
                "step":step,
                "active_flops_cum":step*acct["train_flops_per_step"],
                "train_loss":ce_loss.item(),
                "aux_loss":total_aux.item(),
                "z_loss": total_z.item(),
                "val_loss":val_loss,
                "grad_norm":grad_norm,
                "tok_per_sec":tok_per_sec,
                "lr":cur_lr
               }

            if layer_stats:
                for k in ("entropy","imbalance_cv","max_to_mean","drop_rate"):
                    if k in layer_stats[0]:
                        entry[k]=float(np.mean([s[k] for s in layer_stats]))

                entry["expert_counts_last_layer"]=layer_stats[-1]["counts"].tolist()
                
            history.append(entry)

            print(
                f"[{name}] step {step:4d}/{steps} | train {ce_loss.item():.4f} |"

                f"val {val_loss:.4f} | grad {grad_norm:.2f} | {tok_per_sec:,.0f} tok/s"
                )


    out_path=RESULTS_DIR/f"{name}.json"
    out_path.write_text(
        json.dumps({"name":name,"config":asdict(cfg), "accounting":acct, "history":history},indent=2),encoding='utf-8')

    if save_ckpt:
        torch.save(model.state_dict(),RESULTS_DIR/f"{name}.pt")

    print(f"[Saved] {out_path}")
    return model,history


def test_stage_1_ovefit():
    print("\n---Running Test 1: Overfit 1 Batch ---")
    torch.manual_seed(42)
    cfg=ModelConfig(use_moe=False,d_ff=512)
    model=MiniLM(cfg).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=0.0)
    x,y=get_batch("train",B=8,T=128,device=DEVICE)

    use_cuda=(DEVICE=="cuda")
    ctx=torch.amp.autocast("cuda",dtype=torch.bfloat16) if use_cuda else nullcontext()
    for step in range (1,151):
        opt.zero_grad(set_to_none=True)
        with ctx:
            _,ce_loss,_,_,_=model(x,y)
        ce_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if step in (1,50,100,150):
            print(f" overfit step {step:3d}: loss={ce_loss.item():.4f}")


    assert ce_loss.item()<0.05, f"Overfit test failed! Final loss = {ce_loss.item():.4f}"
    print("[PASS] Stage 1 Overfit Test passed!\n")


def run_stage_1():
    test_stage_1_ovefit()
    cfg=ModelConfig(use_moe=False,d_ff=512)
    train_experiment(cfg,name="01_dense_512",steps=2000,B=32,T=256)


def test_stage_2():
    print("\n----Running Test 2: MoELayer Unit Tests ---")
    torch.manual_seed(42)
    cfg=ModelConfig(use_moe=True,num_routed=8,top_k=2,d_ff_expert=256)
    moe=MoELayer(cfg).to(DEVICE)
    x=torch.randn(4,16,cfg.d_model,device=DEVICE,requires_grad=True)

    out,aux_l,z_l,stats=moe(x)
    assert out.shape==x.shape, f"Bad shape:{out.shape}"
    assert not torch.isnan(out).any(), "NaN is MoE output!"

    out.sum().backward()
    assert moe.router.weight.grad is not None and moe.router.weight.grad.abs().sum()>0, "No router grad!"
    active_expert_grads=sum(1 for e in moe.experts if e.w_down.weight.grad is not None and e.w_down.weight.grad.abs().sum()>0)
    assert active_expert_grads>=cfg.top_k, "Experts didn't receive grads!"
    print(f"[OK] Shape {tuple(out.shape)},router grad flows, {active_expert_grads}/8 experts got grads")
    print(f" [OK] Untrained entropy={stats['entropy']:.3f} (max={math.log(8):.3f}), CV={stats['imbalance_cv']:.3f}")


    m_dense=MiniLM(ModelConfig(use_moe=False,d_ff=512))
    m_2x1=MiniLM(ModelConfig(use_moe=True,num_routed=2,top_k=1,d_ff_expert=512))
    m_8x2=MiniLM(ModelConfig(use_moe=True,num_routed=8,top_k=2,d_ff_expert=256))
    a_dense=account_model(m_dense,m_dense.cfg)["active_ffn_params_per_layer"]
    a_2x1=account_model(m_2x1,m_2x1.cfg)["active_ffn_params_per_layer"]
    a_8x2=account_model(m_8x2,m_8x2.cfg)["active_ffn_params_per_layer"]
    assert abs(a_2x1-a_dense)/a_dense <0.01, "2x1 is not iso-FLOP!"
    assert abs(a_8x2-a_dense)/a_dense <0.01, "8x2 is not iso-FLOP!"

    print("[PASS] Stage 2 verified - all 3 models are iso-active-FLOP!\n")

def run_stage_3():
    PLOTS_DIR.mkdir(parents=True,exist_ok=True)
    print("\n=== STAGE 3: Triggering Expert Collapse (P17 Breaks #1–#3) ===")

    torch.manual_seed(42)
    untrained=MoELayer(ModelConfig(use_moe=True,num_routed=8,top_k=2,d_ff_expert=256)).to(DEVICE)
    with torch.no_grad():
        _,_,_,st_rand=untrained(torch.randn(32,256,256,device=DEVICE))
    
    untrained_pct=(st_rand["counts"]/st_rand["counts"].sum()*100).numpy()

    cfg_nobal=ModelConfig(use_moe=True,num_routed=8,top_k=2,d_ff_expert=256,balance_mode="none",aux_alpha=0.0,z_alpha=0.0)
    _,hist_nobal=train_experiment(cfg_nobal,"03a_moe8x2_nobalance",steps=2000,B=32,T=256)


    cfg_rigged=ModelConfig(use_moe=True,num_routed=8,top_k=2,d_ff_expert=256,balance_mode="none",aux_alpha=0.0,z_alpha=0.0,unbalanced_init_expert0=True)
    _,hist_rigged=train_experiment(cfg_rigged,"03b_moe8x2_rigged_nobalance",steps=2000,B=32,T=256)

    cfg_forced=ModelConfig(use_moe=True,num_routed=8,top_k=2,d_ff_expert=256,balance_mode="none",aux_alpha=0.0,z_alpha=0.0,force_single_expert=True)
    _,hist_forced=train_experiment(cfg_forced,"03c_moe8x2_forced_e0",steps=2000,B=32,T=256)

    def to_pct(counts_list):
        arr=np.array(counts_list,dtype=float)
        return arr/arr.sum()*100.0

    panels = [
        ("Untrained Random Input\n(Looks Deceptively Balanced!)", untrained_pct, "#64748B"),
        (f"Trained — No Load Balancing\n(CV={hist_nobal[-1]['imbalance_cv']:.2f}, val={hist_nobal[-1]['val_loss']:.3f})",
         to_pct(hist_nobal[-1]["expert_counts_last_layer"]), "#D97706"),
        (f"Trained — Rigged Expert 0 Init\n(CV={hist_rigged[-1]['imbalance_cv']:.2f}, val={hist_rigged[-1]['val_loss']:.3f})",
         to_pct(hist_rigged[-1]["expert_counts_last_layer"]), "#DC2626"),
    ]


    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, (title, pct, color) in zip(axes, panels):
        ax.bar(range(8), pct, color=color, edgecolor="black", alpha=0.88)
        ax.axhline(12.5, color="black", linestyle="--", linewidth=1.2, label="Perfect Balance (12.5%)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Expert ID")
        ax.set_xticks(range(8))
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Routed Token Share (%)")
    plt.suptitle("Stage 3 Failure Gallery: MoE Expert Collapse Without Load Balancing", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_expert_collapse.png", dpi=150)
    plt.close()
    print(f"[Saved] {PLOTS_DIR / '01_expert_collapse.png'}")
    print(f"[Summary] Val Losses -> NoBal: {hist_nobal[-1]['val_loss']:.4f} | "
          f"Rigged: {hist_rigged[-1]['val_loss']:.4f} | Forced-E0: {hist_forced[-1]['val_loss']:.4f}")


def test_stage_4():
    print("\n---Running Test 4: Switch Aux Loss Math Assertions ---")
    N,alpha=8,0.01

    logits_u=torch.zeros(100,N,requires_grad=True)
    probs_u=F.softmax(logits_u,dim=-1)
    f_u=torch.full((N,),1.0/N)
    aux_u=alpha * N * torch.sum(f_u*probs_u.mean(dim=0))
    assert abs(aux_u.item() - alpha*1.0)<1e-4, f"Uniform aux failed: {aux_u.item()}"

    logits_c=torch.zeros(100,N)
    logits_c[:,0]=50.0
    logits_c.requires_grad_(True)
    probs_c=F.softmax(logits_c,dim=-1)
    f_c=torch.tensor([1.0]+[0.0]*(N-1))
    aux_c=alpha * N * torch.sum(f_c*probs_c.mean(dim=0))
    assert abs(aux_c.item() - alpha*N)<1e-3, f"Collapsed aux failed: {aux_c.item()}"

    logits_g=torch.zeros(100,N)
    logits_g[:,0]=1.0
    logits_g.requires_grad_(True)
    probs_g=F.softmax(logits_g,dim=-1)
    f_g=torch.tensor([0.8]+[0.2/(N-1)]*(N-1))
    aux_g=alpha*N*torch.sum(f_g*probs_g.mean(dim=0))
    aux_g.backward()
    assert logits_g.grad[:,0].mean().item()>0, "Aux grad should push overloaded Expert 0 DOWN!"
    print(f" [OK] Uniform aux={aux_u.item():.4f} | Collapsed aux= {aux_c.item():.4f} (8x!) | Grad pushes Expert 0 down.")
    print("[PASS] Stage 4 Math Tests passed!\n")


def run_stage_4():
    test_stage_4()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== STAGE 4: Fixing Collapse (Switch Aux Loss + Router Z-Loss) ===")


    cfg_2x1 = ModelConfig(use_moe=True, num_routed=2, top_k=1, d_ff_expert=512,
                          balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3)
    _, h_2x1 = train_experiment(cfg_2x1, "04a_moe2x1_switch", steps=2000, B=32, T=256)


    cfg_8x2 = ModelConfig(use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
                          balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3)
    _, h_8x2 = train_experiment(cfg_8x2, "04b_moe8x2_switch", steps=2000, B=32, T=256, save_ckpt=True)


    cfg_rescue = ModelConfig(use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
                             balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3,
                             unbalanced_init_expert0=True)
    _, h_rescue = train_experiment(cfg_rescue, "04c_moe8x2_rigged_recovered", steps=2000, B=32, T=256)


    cfg_noz = ModelConfig(use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
                          balance_mode="switch_aux", aux_alpha=0.01, z_alpha=0.0)
    _, h_noz = train_experiment(cfg_noz, "04d_highlr_noz", steps=500, B=32, T=256, lr=3e-3)

    cfg_z = ModelConfig(use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
                        balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3)
    _, h_z = train_experiment(cfg_z, "04e_highlr_zloss", steps=500, B=32, T=256, lr=3e-3)

    # Load previous Stage 1 & 3 histories for comparison plot
    load_h = lambda name: json.loads((RESULTS_DIR / f"{name}.json").read_text())["history"]
    h_dense  = load_h("01_dense_512")
    h_nobal  = load_h("03a_moe8x2_nobalance")
    h_rigged = load_h("03b_moe8x2_rigged_nobalance")
    h_forced = load_h("03c_moe8x2_forced_e0")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))


    for label, hist, ls in [
        ("Dense (d_ff=512)", h_dense, "--"),
        ("Forced-E0 (collapsed)", h_forced, ":"),
        ("MoE 2x1 (Switch Aux)", h_2x1, "-"),
        ("MoE 8x2 (Switch Aux)", h_8x2, "-"),
        ("MoE 8x2 Rigged -> Rescued", h_rescue, "-."),
    ]:
        axes[0].plot([e["step"] for e in hist], [e["val_loss"] for e in hist], ls, label=label, lw=1.8)
    axes[0].set_title("Val Loss (Iso-Active-FLOP)", fontweight="bold")
    axes[0].set_xlabel("Step"); axes[0].set_ylabel("Val Cross-Entropy Loss")
    axes[0].set_ylim(bottom=1.8, top=3.2); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7.5)


    for label, hist in [("8x2 NoBal", h_nobal), ("8x2 Switch Aux", h_8x2), ("8x2 Rigged -> Rescued", h_rescue)]:
        axes[1].plot([e["step"] for e in hist], [e["entropy"] for e in hist], label=label, lw=1.8)
    axes[1].axhline(math.log(8), color="black", linestyle="--", lw=1, label="Max ln(8)=2.08")
    axes[1].set_title("Router Entropy Over Training", fontweight="bold")
    axes[1].set_xlabel("Step"); axes[1].set_ylabel("Entropy (nats)")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)


    for label, hist in [
        ("8x2 Rigged (NoBal)", h_rigged),
        ("8x2 NoBal", h_nobal),
        ("8x2 Rigged -> Rescued", h_rescue),
        ("8x2 Switch Aux", h_8x2),
    ]:
        axes[2].plot([e["step"] for e in hist], [e["imbalance_cv"] for e in hist], label=label, lw=1.8)
    axes[2].set_title("Expert Load Imbalance CV (Lower = Balanced)", fontweight="bold")
    axes[2].set_xlabel("Step"); axes[2].set_ylabel("Imbalance CV (std/mean)")
    axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)

    plt.suptitle("Stage 4: Switch Aux Loss Rescues Collapse & Beats Dense at Equal Active FLOPs", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_p17_dense_vs_top1_top2.png", dpi=150)
    plt.close()

    print(f"\n[Saved] {PLOTS_DIR / '02_p17_dense_vs_top1_top2.png'}")
    print(f"[Val Loss] Dense: {h_dense[-1]['val_loss']:.4f} | 2x1: {h_2x1[-1]['val_loss']:.4f} | "
          f"8x2: {h_8x2[-1]['val_loss']:.4f} | Rigged->Rescued: {h_rescue[-1]['val_loss']:.4f} "
          f"(CV: {h_rigged[-1]['imbalance_cv']:.2f} -> {h_rescue[-1]['imbalance_cv']:.2f})")
    if "max_logit" in h_noz[-1]:
        print(f"[High-LR Z-Loss Check] max_logit: NoZ={max(e['max_logit'] for e in h_noz):.2f} vs "
              f"Z-Loss={max(e['max_logit'] for e in h_z):.2f}")


def test_stage_5():
    print("\n--- Running Test 5: Capacity Factor & Token Dropping ---")
    torch.manual_seed(0)
    x = torch.randn(4, 32, 256, device=DEVICE) 

    for cf, lo, hi in [(None, 0.0, 0.0), (0.5, 0.35, 0.65), (2.0, 0.0, 0.05)]:
        cfg = ModelConfig(use_moe=True, num_routed=8, top_k=2, d_ff_expert=256, capacity_factor=cf)
        moe = MoELayer(cfg).to(DEVICE)
        out, aux_l, z_l, st = moe(x)
        dr = st["drop_rate"]
        assert out.shape == x.shape and torch.isfinite(out).all(), f"Bad output for CF={cf}"
        assert lo <= dr <= hi, f"Unexpected drop_rate={dr:.3f} for CF={cf} (expected {lo}..{hi})"
        print(f"  [OK] CF={str(cf):>4} -> drop_rate={dr*100:5.1f}% | out shape={tuple(out.shape)}")
    print("[PASS] Stage 5 Capacity Tests passed!\n")

def run_stage_5():
    test_stage_5()
    print("\n=== STAGE 5: Expert Capacity Factor & Token Dropping Sweep ===")
    cfs = [0.5, 0.75, 1.0, 1.25, None]
    results = {}

    for cf in cfs:
        tag = "none" if cf is None else str(cf).replace(".", "p")
        name = f"05_moe8x2_cf_{tag}"
        json_path = RESULTS_DIR / f"{name}.json"
        if not json_path.exists():
            cfg = ModelConfig(
                use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
                balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3,
                capacity_factor=cf,
            )
            train_experiment(cfg, name, steps=1000)
        results[cf] = json.loads(json_path.read_text())


    labels = [str(cf) if cf is not None else "None\n(Dropless)" for cf in cfs]
    final_vals  = [results[cf]["history"][-1]["val_loss"] for cf in cfs]
    final_drops = [results[cf]["history"][-1]["drop_rate"] * 100.0 for cf in cfs]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))


    ax1 = axes[0]
    x_pos = np.arange(len(cfs))
    bars = ax1.bar(x_pos, final_drops, width=0.5, color="#e76f51", alpha=0.55, label="Token Drop Rate (%)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Capacity Factor (CF)")
    ax1.set_ylabel("Token Drop Rate (%)", color="#c84b31")
    ax1.tick_params(axis="y", labelcolor="#c84b31")
    ax1.set_ylim(0, max(final_drops) * 1.25 + 5)
    for b, d in zip(bars, final_drops):
        ax1.text(b.get_x() + b.get_width() / 2, d + 1.0, f"{d:.1f}%", ha="center", fontsize=9, color="#a0331c")

    ax2 = ax1.twinx()
    ax2.plot(x_pos, final_vals, marker="o", lw=2.5, color="#1d3557", label="Final Val Loss")
    ax2.set_ylabel("Final Val CE Loss (Lower = Better)", color="#1d3557")
    ax2.tick_params(axis="y", labelcolor="#1d3557")
    ax1.set_title("Capacity Factor: Drop Rate vs Final Val Loss")
    ax1.grid(alpha=0.25, axis="y")


    ax_b = axes[1]
    for cf, lbl in zip(cfs, labels):
        h = results[cf]["history"]
        ax_b.plot([r["step"] for r in h], [r["val_loss"] for r in h], lw=2,
                  label=f"CF={lbl.replace(chr(10), ' ')} (drop={h[-1]['drop_rate']*100:.1f}%)")
    ax_b.set_title("Val Loss Curves Across Capacity Factors")
    ax_b.set_xlabel("Step")
    ax_b.set_ylabel("Val Cross-Entropy Loss")
    ax_b.set_ylim(2.1, 3.3)
    ax_b.legend(fontsize=8.5)
    ax_b.grid(alpha=0.3)

    fig.suptitle("Stage 5: How Token Dropping Hurts Quality & Where CF=1.25 Hits the Sweet Spot", fontweight="bold")
    fig.tight_layout()
    out_path = PLOTS_DIR / "03_capacity_drop_vs_loss.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\n[Saved] {out_path}")
    for cf, v, d in zip(cfs, final_vals, final_drops):
        print(f"  CF={str(cf):>4} | drop_rate={d:5.1f}% | final_val_loss={v:.4f}")


def run_stage_6():
    from collections import Counter
    print("\n=== STAGE 6: Expert Specialization Heatmap (Mixtral / CS336 L4 Probe) ===")

    ckpt_path = RESULTS_DIR / "04b_moe8x2_switch.pt"
    probe_path = DATA_DIR / "probe.pt"

    assert ckpt_path.exists(), f"Missing {ckpt_path}! Run Stage 4 with save_ckpt=True first."
    assert probe_path.exists(), f"Missing {probe_path}! Run Stage 0 first."

    cfg = ModelConfig(
        use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
        balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3,
    )
    model = MiniLM(cfg).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    probe = torch.load(probe_path, weights_only=True)
    T = cfg.block_size
    n_seq = len(probe["tokens"]) // T
    n_use = n_seq * T

    toks = probe["tokens"][:n_use].view(n_seq, T)   
    doms = probe["domains"][:n_use].view(n_seq, T)  
    cats = probe["cats"][:n_use].view(n_seq, T) 

    L, E = cfg.n_layer, cfg.num_routed
    dom_counts = np.zeros((L, 2, E), dtype=np.float64)
    cat_counts = np.zeros((L, 5, E), dtype=np.float64)
    top_toks = {0: [Counter() for _ in range(E)], L - 1: [Counter() for _ in range(E)]}

    B = 32
    with torch.no_grad():
        for start in range(0, n_seq, B):
            xb = toks[start:start + B].to(DEVICE)
            db = doms[start:start + B].reshape(-1).numpy()
            cb = cats[start:start + B].reshape(-1).numpy()
            tb = toks[start:start + B].reshape(-1).numpy()

            model(xb)

            for l, block in enumerate(model.blocks):
                idx = block.ffn.last_topk_idx.numpy()  # (B*T, top_k)
                for k in range(cfg.top_k):
                    ex = idx[:, k]
                    np.add.at(dom_counts[l], (db, ex), 1)
                    np.add.at(cat_counts[l], (cb, ex), 1)
                    if l in top_toks:
                        for tid, e_id in zip(tb, ex):
                            top_toks[l][e_id][int(tid)] += 1


    dom_pct = dom_counts / np.maximum(dom_counts.sum(axis=-1, keepdims=True), 1.0) * 100.0
    cat_pct = cat_counts / np.maximum(cat_counts.sum(axis=-1, keepdims=True), 1.0) * 100.0

    assert np.allclose(dom_pct.sum(axis=-1), 100.0, atol=1e-2), "Domain rows don't sum to 100%!"
    assert np.allclose(cat_pct.sum(axis=-1), 100.0, atol=1e-2), "Category rows don't sum to 100%!"
    print(f"[PASS] Stage 6 probe verified on {n_use:,} tokens ({n_seq} sequences) — all rows sum to 100%!\n")

    print("Specialization Strength (Mean |Share - 12.5%|; 0 = uniform, higher = sharper specialization):")
    for l in range(L):
        dom_mad = np.abs(dom_pct[l] - 12.5).mean()
        cat_mad = np.abs(cat_pct[l] - 12.5).mean()
        print(f"  Layer {l}: Domain (Prose/Code) MAD = {dom_mad:5.2f}% | Surface Syntax MAD = {cat_mad:5.2f}%")

    for l in [0, L - 1]:
        print(f"\n--- Layer {l}: Top-8 Most Routed Tokens per Expert ---")
        for e in range(E):
            top8 = [repr(enc.decode([tid])) for tid, _ in top_toks[l][e].most_common(8)]
            print(f"  Expert {e}: {', '.join(top8)}")


    dom_labels = ["Prose", "Code"]
    cat_labels = ["Space", "Punct", "Digit", "PyKW", "Word"]

    fig, axes = plt.subplots(2, L, figsize=(17, 7.2), gridspec_kw={"height_ratios": [1.0, 2.2]})
    for l in range(L):
        # Top row: Macro Domain
        ax_d = axes[0, l]
        im_d = ax_d.imshow(dom_pct[l], cmap="YlOrRd", vmin=0, vmax=35, aspect="auto")
        ax_d.set_title(f"Layer {l} — Domain (%)", fontweight="bold")
        ax_d.set_xticks(range(E))
        ax_d.set_yticks(range(2))
        ax_d.set_yticklabels(dom_labels if l == 0 else [])

        for r in range(2):
            for c in range(E):
                v = dom_pct[l, r, c]
                ax_d.text(c, r, f"{v:.0f}", ha="center", va="center",
                          fontsize=8.5, color="white" if v > 22 else "black")

        # Bottom row: Surface Syntax Categories
        ax_c = axes[1, l]
        im_c = ax_c.imshow(cat_pct[l], cmap="YlOrRd", vmin=0, vmax=35, aspect="auto")
        ax_c.set_title(f"Layer {l} — Surface Syntax (%)", fontweight="bold")
        ax_c.set_xticks(range(E))
        ax_c.set_xlabel("Expert ID")
        ax_c.set_yticks(range(5))
        ax_c.set_yticklabels(cat_labels if l == 0 else [])
        for r in range(5):
            for c in range(E):
                v = cat_pct[l, r, c]
                ax_c.text(c, r, f"{v:.0f}", ha="center", va="center",
                          fontsize=8.5, color="white" if v > 22 else "black")

    fig.suptitle("Stage 6: Expert Specialization Heatmap (Uniform = 12.5% per Expert)", fontweight="bold", fontsize=13)
    fig.tight_layout()
    out_path = PLOTS_DIR / "04_specialization_heatmap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\n[Saved] {out_path}")   


def test_stage_7():
    print("\n--- Running Test 7: DeepSeek-V3 Shared + Fine-Grained + Aux-Loss-Free ---")
    torch.manual_seed(0)

    cfg = ModelConfig(
        use_moe=True, num_routed=16, top_k=3, num_shared=1, d_ff_expert=128,
        balance_mode="deepseek_aux_free", aux_alpha=0.0, z_alpha=1e-3,
        bias_gamma=1e-3, unbalanced_init_expert0=True,
    )
    moe = MoELayer(cfg).to(DEVICE)
    moe.train()

    assert len(moe.shared_experts) == 1, "Expected 1 shared expert!"
    assert not moe.expert_bias.requires_grad, "expert_bias MUST NOT require grad!"

    x = torch.randn(4, 32, 256, device=DEVICE, requires_grad=True)
    out, aux_l, z_l, st = moe(x)

    assert aux_l.item() == 0.0, f"DeepSeek aux-free must have aux_loss=0, got {aux_l.item()}"
    assert moe.expert_bias[0].item() < 0.0, "Overloaded Expert 0 bias should move DOWN (-gamma)!"
    assert moe.expert_bias.max().item() > 0.0, "Underloaded expert bias should move UP (+gamma)!"

    (out.sum() + z_l).backward()
    sh_grad = moe.shared_experts[0].w_down.weight.grad
    assert sh_grad is not None and sh_grad.abs().sum().item() > 0, "Shared expert got no grad!"

    cfgs = [
        ("Dense 512",       ModelConfig(use_moe=False, d_ff=512)),
        ("8x2 Switch",      ModelConfig(use_moe=True, num_routed=8,  top_k=2, num_shared=0, d_ff_expert=256)),
        ("16+1 DeepSeek",   ModelConfig(use_moe=True, num_routed=16, top_k=3, num_shared=1, d_ff_expert=128, balance_mode="deepseek_aux_free")),
        ("32+1 DeepSeek",   ModelConfig(use_moe=True, num_routed=32, top_k=3, num_shared=1, d_ff_expert=128, balance_mode="deepseek_aux_free")),
    ]

    print("  [OK] aux_loss=0.0 | expert_bias has no grad | overloaded E0 pushed down | shared expert grad flows")
    for label, c in cfgs:
        acc = account_model(MiniLM(c), c)
        print(f"  [Iso-FLOP] {label:<14} | Total: {acc['total_params']/1e6:5.2f}M | Active: {acc['active_params']/1e6:5.2f}M | Step FLOPs: {acc['train_flops_per_step']/1e9:6.2f}G")
    print("[PASS] Stage 7 DeepSeek-V3 Tests passed!\n")


def run_stage_7():
    test_stage_7()
    print("\n=== STAGE 7: DeepSeek-V3 Fine-Grained + Shared + Aux-Loss-Free Showdown ===")

    configs = {
        "07a_deepseek_16p1": ModelConfig(
            use_moe=True, num_routed=16, top_k=3, num_shared=1, d_ff_expert=128,
            balance_mode="deepseek_aux_free", aux_alpha=0.0, z_alpha=1e-3, bias_gamma=1e-3,
        ),
        "07b_deepseek_32p1": ModelConfig(
            use_moe=True, num_routed=32, top_k=3, num_shared=1, d_ff_expert=128,
            balance_mode="deepseek_aux_free", aux_alpha=0.0, z_alpha=1e-3, bias_gamma=1e-3,
        ),
    }

    for name, cfg in configs.items():
        json_path = RESULTS_DIR / f"{name}.json"
        if not json_path.exists():
            train_experiment(cfg, name, steps=2000)

    runs = [
        ("Dense (512)",             "01_dense_512",       ModelConfig(use_moe=False, d_ff=512), "#1d3557", "--"),
        ("8x2 Switch Aux",          "04b_moe8x2_switch",  ModelConfig(use_moe=True, num_routed=8, top_k=2, d_ff_expert=256), "#e76f51", "-"),
        ("16+1 DeepSeek Aux-Free",  "07a_deepseek_16p1",  configs["07a_deepseek_16p1"], "#2a9d8f", "-"),
        ("32+1 DeepSeek Aux-Free",  "07b_deepseek_32p1",  configs["07b_deepseek_32p1"], "#7209b7", "-"),
    ]
    data = {name: json.loads((RESULTS_DIR / f"{name}.json").read_text()) for _, name, _, _, _ in runs}

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for label, name, _, color, ls in runs:
        h = data[name]["history"]
        flops_t = [r["active_flops_cum"] / 1e12 for r in h]
        vals = [r["val_loss"] for r in h]
        ax.plot(flops_t, vals, lw=2.2, color=color, ls=ls, label=f"{label} ({vals[-1]:.3f})")
    ax.set_title("Val Loss vs Active FLOPs (Iso-FLOP)")
    ax.set_xlabel("Cumulative Active FLOPs (TFLOPs)")
    ax.set_ylabel("Val Cross-Entropy Loss")
    ax.set_ylim(1.9, 3.2)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for label, name, _, color, ls in runs[1:]:
        h = data[name]["history"]
        ax.plot([r["step"] for r in h], [r["imbalance_cv"] for r in h], lw=2.0, color=color, label=label)
    ax.set_title("Load Imbalance CV (Aux-Loss-Free Works!)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Imbalance CV (std/mean, Lower = Better)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    ax = axes[2]
    tot_m, final_v, lbls, cols = [], [], [], []
    for label, name, cfg, color, _ in runs:
        acc = account_model(MiniLM(cfg), cfg)
        tot_m.append(acc["total_params"] / 1e6)
        final_v.append(data[name]["history"][-1]["val_loss"])
        lbls.append(label)
        cols.append(color)
    ax.plot(tot_m, final_v, lw=2.0, color="#555555", alpha=0.5, zorder=1)
    for x_m, y_v, lb, c in zip(tot_m, final_v, lbls, cols):
        ax.scatter(x_m, y_v, s=110, color=c, zorder=2)
        ax.annotate(f"{lb}\n({y_v:.3f})", (x_m, y_v), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8, color=c, fontweight="bold")
    ax.set_title("Sparse Scaling at Equal ~15.5M Active Params")
    ax.set_xlabel("Total Parameters (Millions)")
    ax.set_ylabel("Final Val Loss (Lower = Better)")
    ax.set_xlim(min(tot_m) - 2, max(tot_m) + 3)
    ax.set_ylim(min(final_v) - 0.08, max(final_v) + 0.08)
    ax.grid(alpha=0.3)

    fig.suptitle("Stage 7: DeepSeek-V3 MoE (Fine-Grained + Shared + Aux-Loss-Free) vs Switch vs Dense", fontweight="bold")
    fig.tight_layout()
    out_path = PLOTS_DIR / "05_quality_per_active_flop.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\n[Saved] {out_path}")
    for label, name, _, _, _ in runs:
        h = data[name]["history"][-1]
        cv = h.get("imbalance_cv", 0.0)
        print(f"  {label:<24} | val={h['val_loss']:.4f} | aux={h.get('aux_loss', 0.0):.4f} | CV={cv:.3f}")


def test_stage_8():
    print("\n--- Running Test 8: Sequence Routing & Small-Data Slicing ---")
    torch.manual_seed(0)
    x = torch.randn(4, 32, 256, device=DEVICE)

    cfg_seq = ModelConfig(use_moe=True, num_routed=8, top_k=2, d_ff_expert=256, routing_mode="sequence")
    moe_seq = MoELayer(cfg_seq).to(DEVICE)
    moe_seq.eval()
    out_s, _, _, _ = moe_seq(x)
    idx_s = moe_seq.last_topk_idx.view(4, 32, 2)
    assert (idx_s == idx_s[:, :1, :]).all(), "Sequence routing gave different experts inside a sequence!"

    cfg_tok = ModelConfig(use_moe=True, num_routed=8, top_k=2, d_ff_expert=256, routing_mode="token")
    moe_tok = MoELayer(cfg_tok).to(DEVICE)
    moe_tok.eval()
    out_t, _, _, _ = moe_tok(x)
    idx_t = moe_tok.last_topk_idx.view(4, 32, 2)
    assert not (idx_t == idx_t[:, :1, :]).all(), "Token routing should vary across tokens!"


    xb, yb = get_batch("train", B=4, T=64, device=DEVICE, data_frac=0.05)
    assert xb.shape == (4, 64) and yb.shape == (4, 64)
    print("  [OK] Sequence routing locks all T tokens to 1 expert pair | Token routing varies per token | data_frac=0.05 works")
    print("[PASS] Stage 8 Unit Tests passed!\n")

def run_stage_8():
    test_stage_8()
    print("\n=== STAGE 8: P18 Break Suite (Batch Size, Small-Data Overfit, Sequence Routing) ===")

    batch_sizes = [2, 4, 16, 32]
    b_res = {}
    for B_cur in batch_sizes:
        name = f"08a_batch_B{B_cur}"
        jp = RESULTS_DIR / f"{name}.json"
        if not jp.exists():
            cfg = ModelConfig(
                use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
                balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3,
            )
            train_experiment(cfg, name, steps=400, B=B_cur, eval_every=100)
        b_res[B_cur] = json.loads(jp.read_text())


    sd_cfgs = {
        "08b_smalldata_dense": ModelConfig(use_moe=False, d_ff=512),
        "08b_smalldata_moe32": ModelConfig(
            use_moe=True, num_routed=32, top_k=3, num_shared=1, d_ff_expert=128,
            balance_mode="deepseek_aux_free", aux_alpha=0.0, z_alpha=1e-3, bias_gamma=1e-3,
        ),}

    sd_res = {}
    for name, cfg in sd_cfgs.items():
        jp = RESULTS_DIR / f"{name}.json"
        if not jp.exists():
            train_experiment(cfg, name, steps=1000, data_frac=0.05)
        sd_res[name] = json.loads(jp.read_text())

    tok_jp = RESULTS_DIR / "05_moe8x2_cf_none.json"
    if not tok_jp.exists():
        cfg_tok = ModelConfig(
            use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
            balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3, routing_mode="token",
        )
        train_experiment(cfg_tok, "05_moe8x2_cf_none", steps=1000)
    tok_res = json.loads(tok_jp.read_text())

    seq_name = "08c_moe8x2_seq_routing"
    seq_jp = RESULTS_DIR / f"{seq_name}.json"
    if not seq_jp.exists():
        cfg_seq = ModelConfig(
            use_moe=True, num_routed=8, top_k=2, d_ff_expert=256,
            balance_mode="switch_aux", aux_alpha=0.01, z_alpha=1e-3, routing_mode="sequence",
        )
        train_experiment(cfg_seq, seq_name, steps=1000)
    seq_res = json.loads(seq_jp.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9))

    ax1 = axes[0]
    x_pos = np.arange(len(batch_sizes))
    tps = [np.mean([r["tok_per_sec"] for r in b_res[b]["history"][1:]]) for b in batch_sizes]
    cvs = [np.mean([r["imbalance_cv"] for r in b_res[b]["history"][1:]]) for b in batch_sizes]
    bars = ax1.bar(x_pos, [t / 1000.0 for t in tps], width=0.5, color="#2a9d8f", alpha=0.65, label="Throughput (k tok/s)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"B={b}" for b in batch_sizes])
    ax1.set_xlabel("Batch Size (B)")
    ax1.set_ylabel("Throughput (k tok/s)", color="#1f7a6e")
    ax1.tick_params(axis="y", labelcolor="#1f7a6e")
    for bar, t in zip(bars, tps):
        ax1.text(bar.get_x() + bar.get_width() / 2, t / 1000.0 + 0.4, f"{t/1000:.1f}k", ha="center", fontsize=8.5, color="#1f7a6e")
    ax1_r = ax1.twinx()
    ax1_r.plot(x_pos, cvs, marker="o", lw=2.3, color="#e63946", label="Mean Load CV")
    ax1_r.set_ylabel("Mean Imbalance CV (Lower = Better)", color="#e63946")
    ax1_r.tick_params(axis="y", labelcolor="#e63946")
    ax1.set_title("Break 1: Batch Size -> Speed & Load Noise")
    ax1.grid(alpha=0.25, axis="y")


    ax2 = axes[1]
    for name, lbl, col in [
        ("08b_smalldata_dense", "Dense (15.5M)", "#1d3557"),
        ("08b_smalldata_moe32", "32+1 MoE (26.9M)", "#7209b7"),
    ]:
        h = sd_res[name]["history"]
        st = [r["step"] for r in h]
        tr = [r["train_loss"] for r in h]
        va = [r["val_loss"] for r in h]
        ax2.plot(st, va, lw=2.3, color=col, ls="-",  label=f"{lbl} Val ({va[-1]:.2f})")
        ax2.plot(st, tr, lw=1.8, color=col, ls="--", alpha=0.75, label=f"{lbl} Train ({tr[-1]:.2f})")
    ax2.set_title("Break 2: Small-Data (5%) Overfitting Trap")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.set_ylim(0.5, 4.5)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    ax3 = axes[2]
    for res, lbl, col in [
        (tok_res, "Token-Level Routing", "#2a9d8f"),
        (seq_res, "Sequence-Level Routing", "#e76f51"),
    ]:
        h = res["history"]
        mean_cv = np.mean([r["imbalance_cv"] for r in h[1:]])
        ax3.plot([r["step"] for r in h], [r["val_loss"] for r in h], lw=2.3, color=col,
                 label=f"{lbl}\n(val={h[-1]['val_loss']:.3f}, CV={mean_cv:.2f})")
    ax3.set_title("Break 3: Token-Level vs Sequence-Level Routing")
    ax3.set_xlabel("Step")
    ax3.set_ylabel("Val Cross-Entropy Loss")
    ax3.set_ylim(2.2, 3.6)
    ax3.legend(fontsize=8.5)
    ax3.grid(alpha=0.3)

    fig.suptitle("Stage 8 Failure Gallery: Where MoE Breaks (Small Batch, Small Data, Coarse Routing)", fontweight="bold")
    fig.tight_layout()
    out_path = PLOTS_DIR / "06_p18_break_gallery.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\n[Saved] {out_path}")

    print("\n--- Break 1 (Batch Size) ---")
    for b, t, c in zip(batch_sizes, tps, cvs):
        print(f"  B={b:2d} | {t:8,.0f} tok/s | mean_CV={c:.3f}")
    print("\n--- Break 2 (Small-Data 5% Overfitting) ---")
    for name in sd_cfgs:
        h = sd_res[name]["history"][-1]
        print(f"  {name:<22} | train={h['train_loss']:.4f} | val={h['val_loss']:.4f} | gap(val-train)={h['val_loss']-h['train_loss']:+.4f}")
    print("\n--- Break 3 (Token vs Sequence Routing) ---")
    for lbl, res in [("Token-Level", tok_res), ("Sequence-Level", seq_res)]:
        h = res["history"]
        print(f"  {lbl:<16} | val={h[-1]['val_loss']:.4f} | mean_CV={np.mean([r['imbalance_cv'] for r in h[1:]]):.3f}")






if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",type=str,required=True)
    args=parser.parse_args()

    if args.stage in ("0","all"):
        prepare_data()
        test_stage_0()

    elif args.stage in ("1","all"):
        run_stage_1()

    elif args.stage in ("2","all"):
        test_stage_2()

    elif args.stage in ("3","all"):
        run_stage_3()

    elif args.stage in ("4","all"):
        run_stage_4()

    elif args.stage in ("5","all"):
        run_stage_5()

    elif args.stage in ("6","all"):
        run_stage_6()

    elif args.stage in ("7","all"):
        run_stage_7()

    elif args.stage in ("8","all"):
        run_stage_8()


    



    
    
        




