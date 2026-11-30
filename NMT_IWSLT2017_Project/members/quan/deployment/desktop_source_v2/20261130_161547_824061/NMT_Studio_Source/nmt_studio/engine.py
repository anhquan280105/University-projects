"""Offline inference, adapted from the accepted Step7 notebook. One worker at a time."""
import sys, importlib.util, types, inspect, hashlib, json, time, unicodedata, gc
from pathlib import Path
from contextlib import contextmanager
import torch
from sacremoses import MosesTokenizer, MosesDetokenizer
PAD, UNK, BOS, EOS = 0,1,2,3
MAX_STEPS = 60
SPECS = json.loads(Path(__file__).with_name('specs.json').read_text(encoding='utf-8'))
NAMES = tuple(SPECS)
DEVICE = torch.device('cpu')
BUNDLE = None
LOADED = {}
MANIFEST = None
VOCAB_SHA = {'en':'84f224145eb55c3bcb63b9ce6170f14b97c05eb3a0d8a6cee08e7956dbf9fe45','de':'27ff05406bb0e1cb965cdb7d95512eec782dabb7135da30fc9f0d959dc9be13e'}

def digest(p, algorithm='sha256'):
    h=hashlib.new(algorithm)
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def read_vocab(p):
    v=json.loads(p.read_text(encoding='utf-8-sig'))
    for k in ('token_to_id','stoi','word2idx','token2id'):
        if isinstance(v,dict) and k in v: v=v[k]; break
    if isinstance(v,list): v={t:i for i,t in enumerate(v)}
    if not isinstance(v,dict) or not all(isinstance(i,int) and not isinstance(i,bool) for i in v.values()): raise ValueError(f'Vocabulary schema: {p}')
    if set(v.values())!=set(range(len(v))) or len(set(v.values()))!=len(v): raise ValueError(f'Vocabulary IDs không liên tục: {p}')
    for i,t in enumerate(('<pad>','<unk>','<bos>','<eos>')):
        if v.get(t)!=i: raise ValueError(f'Special token {t}: {p}')
    return v

def encode(text):
    if not isinstance(text,str) or not text.strip(): raise ValueError('Nhập câu tiếng Anh không rỗng.')
    text=' '.join(unicodedata.normalize('NFC',text).split())
    tokens=TOKENIZER.tokenize(text,return_str=False,escape=True)
    return [VE.get(t,UNK) for t in tokens]+[EOS]

@contextmanager
def isolated_src(source):
    # Tránh import nhầm src.models giữa các thành viên và không tạo __pycache__ trong Drive.
    old={k:v for k,v in sys.modules.items() if k=='src' or k.startswith('src.')}
    old_bytecode=sys.dont_write_bytecode
    for k in old: sys.modules.pop(k,None)
    sys.dont_write_bytecode=True
    src_dir=source.parent.parent
    for name,paths in [('src',[src_dir,BUNDLE/'shared'/'src']),('src.models',[source.parent,BUNDLE/'shared'/'src'/'models'])]:
        pkg=types.ModuleType(name); pkg.__path__=[str(p) for p in paths]; sys.modules[name]=pkg
    try: yield
    finally:
        for k in list(sys.modules):
            if k=='src' or k.startswith('src.'): sys.modules.pop(k,None)
        sys.modules.update(old); sys.dont_write_bytecode=old_bytecode

def import_original(p):
    with isolated_src(p):
        name='src.models.'+p.stem
        spec=importlib.util.spec_from_file_location(name,p)
        module=importlib.util.module_from_spec(spec); sys.modules[name]=module; spec.loader.exec_module(module)
    return module

def construct(cls,values):
    sig=inspect.signature(cls); kw={k:values[k] for k in sig.parameters if k in values}
    missing=[k for k,p in sig.parameters.items() if k not in kw and p.default is inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL,p.VAR_KEYWORD)]
    if missing: raise TypeError(f'{cls.__name__}{sig}: chưa hỗ trợ tham số {missing}')
    return cls(**kw)

def build_model(name,mod):
    # Aliases chỉ dùng nếu tham số thật tồn tại trong signature constructor.
    common=dict(embedding_dim=256,emb_dim=256,hidden_dim=512,hidden_size=512,num_layers=2,n_layers=2,dropout=0.3,pad_idx=PAD,pad_id=PAD,padding_idx=PAD,src_pad_idx=PAD,tgt_pad_idx=PAD,src_pad_id=PAD,tgt_pad_id=PAD,bos_id=BOS,eos_id=EOS,device=DEVICE)
    if name=='LSTM':
        enc=construct(mod.Encoder,dict(common,input_dim=len(VE),vocab_size=len(VE),src_vocab_size=len(VE)))
        dec=construct(mod.Decoder,dict(common,output_dim=len(VD),vocab_size=len(VD),tgt_vocab_size=len(VD)))
        return mod.Seq2Seq(enc,dec)
    if name=='Bahdanau':
        return construct(mod.Seq2SeqBahdanau,dict(common,src_vocab_size=len(VE),tgt_vocab_size=len(VD),source_vocab_size=len(VE),target_vocab_size=len(VD),en_vocab_size=len(VE),de_vocab_size=len(VD),input_dim=len(VE),output_dim=len(VD),src_vocab=len(VE),tgt_vocab=len(VD)))
    return mod.TransformerNMT(len(VE),len(VD),d_model=512,n_heads=4,num_encoder_layers=6,num_decoder_layers=6,d_ff=1024,dropout=0.3,attn_dropout=0.1,max_len=256,norm_first=True,tie_output_embedding=True,pad_id=PAD)


def projection(model):
    hits=[(n,m) for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and m.out_features==len(VD)]
    if len(hits)!=1: raise ValueError(f'Không xác định duy nhất output projection Bahdanau: {[n for n,m in hits]}')
    return hits[0][1]

def text_from_ids(ids):
    tokens=[]
    for i in ids:
        if i==EOS: break
        if i not in (PAD,BOS): tokens.append(ID2DE.get(i,'<unk>'))
    return DETOK.detokenize(tokens)

@torch.inference_mode()
def decode(name,model,ids,max_steps=MAX_STEPS,trace=False):
    if not ids or ids[-1]!=EOS or len(ids)>256: raise ValueError('Nguồn phải kết thúc EOS, dài tối đa 256 IDs.')
    if not 1<=max_steps<=255: raise ValueError('max_steps phải từ 1 đến 255')
    src=torch.tensor([ids],dtype=torch.long,device=DEVICE)
    # Nhung encoder dùng packed lengths; lengths ở CPU tương thích pack_padded_sequence.
    if name=='LSTM': _,h,c=model.encoder(src,src_lengths=torch.tensor([len(ids)],dtype=torch.long))
    elif name=='Bahdanau': memory,state,mask=model.encode(src); out=projection(model)
    elif name=='Transformer': memory,mask=model.encode(src)
    else: raise ValueError(name)
    token=torch.tensor([BOS],dtype=torch.long,device=DEVICE); prefix=token.unsqueeze(0); generated=[]; steps=[]
    for j in range(max_steps):
        if name=='LSTM': logits,h,c=model.decoder(token,h,c)
        elif name=='Bahdanau': features,state,_=model.decode_step(token,state,memory,mask); logits=out(features)
        else: logits=model.decode(prefix,memory,mask)[:,-1,:]
        if tuple(logits.shape)!=(1,len(VD)): raise ValueError(f'Unexpected logits {tuple(logits.shape)}')
        if not torch.isfinite(logits).all().item(): raise ValueError('Nonfinite logits')
        token=logits.argmax(dim=-1); idx=int(token.item()); generated.append(idx)
        if trace:
            probs=logits.float().softmax(-1)[0]; scores,top=probs.topk(min(5,len(VD)))
            steps.append(dict(step=j+1,chosen_id=idx,chosen_token=ID2DE[idx],eos_probability=float(probs[EOS]),top5=[dict(id=i,token=ID2DE[i],probability=p) for i,p in zip(top.tolist(),scores.tolist())]))
        if idx==EOS: break
        if name=='Transformer': prefix=torch.cat([prefix,token[:,None]],dim=1)
    return generated,steps



def checked(rel):
    p=BUNDLE/rel
    expected=MANIFEST['files'].get(rel)
    if not expected or not p.is_file(): raise FileNotFoundError(f'Missing bundle file: {rel}')
    if p.stat().st_size!=expected['bytes'] or digest(p)!=expected['sha256']:
        raise ValueError(f'Checksum mismatch: {rel}')
    return p

def initialize(bundle, device='cpu', threads=1):
    global BUNDLE, DEVICE, MANIFEST, VE, VD, ID2DE, TOKENIZER, DETOK
    bundle=Path(bundle).resolve()
    if device not in ('cpu','cuda'): raise ValueError('Invalid device')
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable. Install CUDA-enabled PyTorch or select CPU.')
    if BUNDLE==bundle and str(DEVICE)==device and MANIFEST is not None:
        torch.set_num_threads(threads); return
    LOADED.clear(); gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    BUNDLE=bundle; DEVICE=torch.device(device); MANIFEST=None
    man=json.loads((bundle/'manifest.json').read_text(encoding='utf-8'))
    if man.get('format')!='nmt-studio-1' or set(man.get('models',{}))!=set(SPECS): raise ValueError('Invalid or incomplete model bundle')
    MANIFEST=man
    try:
        for rel in man['files']:
            if Path(rel).suffix=='.py': checked(rel)
        vs=[]
        for l in ('en','de'):
            p=checked(f'vocab/vocab_{l}.json')
            if digest(p)!=VOCAB_SHA[l]: raise ValueError('Vocabulary differs from accepted Step7')
            vs.append(read_vocab(p))
        VE,VD=vs; ID2DE={i:t for t,i in VD.items()}
        TOKENIZER=MosesTokenizer(lang='en'); DETOK=MosesDetokenizer(lang='de')
        torch.set_num_threads(threads)
        if DEVICE.type=='cuda':
            torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    except Exception:
        MANIFEST=None; raise

def get_model(name):
    if MANIFEST is None: raise RuntimeError('Initialize the model bundle first')
    if name not in SPECS: raise ValueError(name)
    if name in LOADED: return LOADED[name]
    # Lazy load; retain only one model to limit memory usage.
    LOADED.clear(); gc.collect()
    if DEVICE.type=='cuda': torch.cuda.empty_cache()
    s=SPECS[name]; p=checked(f"models/{name}/src/models/{Path(s['source']).name}")
    alg,expected=s['source_hash']
    if digest(p,alg)!=expected: raise ValueError('Architecture differs from accepted Step7')
    mod=import_original(p); model=build_model(name,mod)
    state=torch.load(checked(f'models/{name}/weights.pt'),map_location='cpu',weights_only=True)
    if not isinstance(state,dict) or not state or not all(torch.is_tensor(v) for v in state.values()): raise ValueError('Expected tensor-only state dict')
    model.load_state_dict(state,strict=True); del state
    if sum(p.numel() for p in model.parameters())!=s['expected_params']: raise ValueError('Parameter count mismatch')
    if not all(torch.isfinite(p).all().item() for p in model.parameters()): raise ValueError('Nonfinite weights')
    model.float().eval().to(DEVICE); LOADED[name]=model
    return model

def translate(name, text, max_steps=60, trace=False):
    ids=encode(text)
    if len(ids)>256: raise ValueError('Input exceeds 255 source tokens + EOS. Split the text into shorter sentences.')
    model=get_model(name)
    if DEVICE.type=='cuda': torch.cuda.synchronize(DEVICE)
    t=time.perf_counter(); generated,steps=decode(name,model,ids,max_steps,trace)
    if DEVICE.type=='cuda': torch.cuda.synchronize(DEVICE)
    latency=(time.perf_counter()-t)*1000
    output=text_from_ids(generated)
    return dict(model=name,source_en=text,translation_de=output,source_ids=ids,source_tokens=[next_token for next_token in [*TOKENIZER.tokenize(' '.join(unicodedata.normalize('NFC',text).split()),return_str=False,escape=True),'<eos>']],generated_ids=generated,generated_tokens=[ID2DE[i] for i in generated],source_unk=ids.count(UNK),unk_tokens=generated.count(UNK),contains_eos=EOS in generated,hit_limit=EOS not in generated and len(generated)==max_steps,empty_prediction=not output.strip(),latency_ms=latency,max_steps=max_steps,trace=steps,device=str(DEVICE))
