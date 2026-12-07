import json, random, time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
torch.set_num_threads(4)
torch.manual_seed(42)
random.seed(42)
name="taobao-mnn/MNN-Pocket-0.3B"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
out=Path("results"); out.mkdir(exist_ok=True)
def prompt(q):
    return tok.apply_chat_template([{"role":"user","content":q}], tokenize=False, add_generation_prompt=True)
tests=["Сколько будет 23 плюс 19? Ответь числом.","Назови столицу Италии.","Объясни, зачем нужен холодильник.","What is 12 plus 15?","Перечисли числа от 1 до 10."]
def evaluate(m):
    m.eval()
    result=[]
    for q in tests:
        x=tok(prompt(q),return_tensors="pt",add_special_tokens=False)
        t=time.monotonic()
        with torch.no_grad():
            y=m.generate(**x,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id)
        result.append({"question":q,"answer":tok.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True),"seconds":time.monotonic()-t})
    return result
before=evaluate(model)
(out/"before.json").write_text(json.dumps(before,ensure_ascii=False,indent=2))
model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
model.print_trainable_parameters()
from dataset import build
pairs=build()
random.shuffle(pairs)
(out/"dataset.json").write_text(json.dumps(pairs,ensure_ascii=False,indent=2))
model.train()
opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4)
for i,(q,a) in enumerate(pairs):
    p=tok(prompt(q),add_special_tokens=False).input_ids
    full=tok(tok.apply_chat_template([{"role":"user","content":q},{"role":"assistant","content":a}],tokenize=False),add_special_tokens=False).input_ids
    assert full[:len(p)]==p and len(full)>len(p), "chat template mismatch"
    x=torch.tensor([full]); labels=x.clone(); labels[:,:len(p)]=-100
    opt.zero_grad()
    loss=model(input_ids=x,labels=labels,use_cache=False).loss
    loss.backward(); opt.step()
    if i%20==0: print(i,float(loss.detach()),flush=True)
model.save_pretrained(out/"adapter")
after=evaluate(model)
(out/"after.json").write_text(json.dumps(after,ensure_ascii=False,indent=2))
print(json.dumps({"before":before,"after":after},ensure_ascii=False),flush=True)
