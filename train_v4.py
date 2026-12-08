import json, random, time, re
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from dataset import build
torch.set_num_threads(4)
torch.manual_seed(42)
rng=random.Random(43)
out=Path("results"); out.mkdir(exist_ok=True)
name="taobao-mnn/MNN-Pocket-0.3B"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32)
def prompt(q):
    return tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
tests=[("Сколько будет 23 плюс 19? Ответь числом.","42"),("Назови столицу Италии.","Рим"),("Объясни, зачем нужен холодильник.","хран"),("What is 12 plus 15?","27"),("Перечисли числа от 1 до 10.","1, 2, 3, 4, 5, 6, 7, 8, 9, 10")]
for a in range(31,51):
    tests.extend([(f"Сложи {a} и 7.",str(a+7)),(f"Вычти 8 из {a}.",str(a-8)),(f"Умножь {a} на 2.",str(a*2))])
for w in ["берёза","океан","планета","собака","корабль","песок","кресло"]:
    tests.extend([(f"Напиши слово «{w}» заглавными буквами.",w.upper()),(f"Повтори только слово «{w}».",w),(f"Назови первую букву слова «{w}».",w[0]),(f"Сколько букв в слове «{w}»?",str(len(w))),(f"Назови последнюю букву слова «{w}».",w[-1])])
tests.extend([("What color is snow?","white"),("What is the opposite of hot?","cold"),("How many days are in a week?","7"),("Назови столицу Франции.","Париж"),("Как называется детёныш кошки?","котёнок"),("Какой прибор показывает время?","часы"),("Сколько минут в часе?","60"),("Какой цвет у снега?","белый"),("Что тяжелее: килограмм железа или килограмм ваты?","одинаково"),("Скажи по-русски hello.","привет")])
def evaluate(m,stage):
    m.eval()
    rows=[]
    for q,expected in tests:
        x=tok(prompt(q),return_tensors="pt",add_special_tokens=False)
        with torch.no_grad():
            y=m.generate(**x,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id)
        answer=tok.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip()
        ok=answer.rstrip(".").casefold()==expected.casefold()
        if q.startswith("Напиши слово"): ok=answer.rstrip(".")==expected
        if q.startswith("Объясни, зачем"): ok=bool(re.search(r"хран|охлаж|свеж|порт",answer,re.I)) and len(set(answer.lower().split()))>=4
        if q.startswith("What is"): ok=bool(re.fullmatch(r"(?:12 plus 15 equals |the answer is )?27[.!]?",answer,re.I))
        rows.append(dict(question=q,expected=expected,answer=answer,exact_match=ok))
    (out/f"{stage}.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print(stage,"exact matches",sum(x["exact_match"] for x in rows),"/",len(rows),flush=True)
    print(json.dumps(rows[:5],ensure_ascii=False),flush=True)
# Open Russian instruction corpus; fail explicitly if unavailable.
ds=load_dataset("IlyaGusev/ru_turbo_alpaca",split="train",streaming=True,trust_remote_code=True)
pairs=[]
blocked={q.casefold().strip() for q,_ in tests}
for row in ds.shuffle(seed=43,buffer_size=2000):
    q=str(row.get("instruction") or "").strip()
    extra=str(row.get("input") or "").strip()
    a=str(row.get("output") or "").strip()
    if extra: q+="\n"+extra
    if q and a and q.casefold() not in blocked and re.search("[А-Яа-яЁё]",q) and re.search("[А-Яа-яЁё]",a) and len(q)<400 and len(a)<600:
        pairs.append((q,a))
    if len(pairs)>=10000: break
assert len(pairs)>=1000, f"Insufficient usable rows: {len(pairs)}"
extra_pairs=[]
for q,a in [("Привет!","Привет! Чем могу помочь?"),("Спасибо!","Пожалуйста!"),("Доброе утро!","Доброе утро!"),("До свидания!","До свидания!"),("Что делать, если не знаешь ответ?","Сказать, что не знаю, и уточнить информацию."),("Для чего нужна дверь?","Чтобы входить и выходить из помещения."),("Зачем нужен чайник?","Чтобы нагревать воду."),("Для чего нужен шкаф?","Для хранения вещей."),("Зачем мыть руки?","Чтобы удалить грязь и микробы."),("What is 8 plus 9?","17"),("What is the opposite of big?","small"),("What animal says meow?","cat")]:
    extra_pairs.append((q,a))
pairs=list(dict.fromkeys((q,a) for q,a in pairs+build()+extra_pairs if q.casefold().strip() not in blocked))
rng.shuffle(pairs)
(out/"dataset_stats.json").write_text(json.dumps({"source":"IlyaGusev/ru_turbo_alpaca","unique_pairs":len(pairs)},indent=2))
assert Path("previous/adapter/adapter_model.safetensors").is_file(), "Missing v3 adapter"
model=PeftModel.from_pretrained(model,"previous/adapter",is_trainable=True)
evaluate(model,"before")
opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=3e-5)
model.train()
start=time.monotonic()
steps=0
losses=[]
for q,a in pairs:
    if time.monotonic()-start>7200: break
    p=tok(prompt(q),add_special_tokens=False).input_ids
    full=tok(tok.apply_chat_template([{"role":"user","content":q},{"role":"assistant","content":a}],tokenize=False),add_special_tokens=False).input_ids
    if full[:len(p)]!=p or len(full)>256 or len(full)<=len(p): continue
    x=torch.tensor([full]); labels=x.clone(); labels[:,:len(p)]=-100
    opt.zero_grad()
    loss=model(input_ids=x,labels=labels,use_cache=False).loss
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    steps+=1
    losses.append(float(loss.detach()))
    if steps%50==0: print(steps,"mean_loss",sum(losses[-50:])/50,flush=True)
    if steps%500==0: model.save_pretrained(out/"checkpoint")
assert steps>0
model.save_pretrained(out/"adapter")
(out/"training_stats.json").write_text(json.dumps({"steps":steps,"seconds":time.monotonic()-start}))
evaluate(model,"after")
