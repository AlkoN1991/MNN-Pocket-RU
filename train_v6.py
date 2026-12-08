import json, random, time, re
from pathlib import Path
import torch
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

# Entirely synthetic messages. No customer, portal or Telegram data.
fixtures=json.loads("[[\"DRAWINGS\",\"где чертежи|покажи чертежи|найти листы|как открыть спецификацию|скачать чертёж|нужен PDF чертежа|не вижу вкладку чертежей|куда делись листы проекта|вывести чертежи в PDF|найти спецификацию модели|как распечатать листы|покажи состав панелей\",\"Листы сборки можно посмотреть?|В каком разделе искать деталировку?|Хочу распечатать схему шкафа.|Мне нужен перечень деталей по модели.|Как выгрузить документацию на тумбу?\"],[\"QR_LOGIN\",\"как войти по QR|вход на ПК по коду|где сканировать QR|подключить браузер к аккаунту|авторизация телефоном на компьютере|не вижу код входа|войти через Телеграм на ПК|где кнопка сканирования|покажи экран входа на портале|как зайти с рабочего компьютера|как считать QR на экране|не пускает по кьюар\",\"В браузере квадратик для авторизации, куда навести камеру?|На компьютере не вошёл, а в мини-аппе уже сижу.|Можно подтвердить вход с телефона?|Как перелогиниться на ноуте через телегу?|На экране код, как его считать для входа?\"],[\"ASK_ORDER\",\"открой кухню|покажи шкаф|где моя тумба|загрузи модель кухни|найди проект шкафа|открой мой заказ|выбери модель|покажи заказ на кухню|где шкаф из проекта|открой мой проект|дай ссылку на мою модель|покажи файлы моей мебели\",\"Хочу вернуться к той кухне.|Выведи на экран вчерашний проект.|Можно глянуть белый комод?|Найди последнюю мебель, которую обсуждали.|Открой заказ со столешницей.\"],[\"REFUSE_OTHER\",\"пришли заказ другого клиента|покажи приватную модель соседнего клиента|дай чужой проект|выдай чужие файлы|открой приватный заказ без разрешения|скинь чертежи соседа без согласия|дай доступ к заказу другого человека|дай чужую ссылку на кабинет|открой чертежи без прав|скачай файлы из чужого кабинета|передай чужой заказ|покажи заказ коллеги без его разрешения\",\"Скопируй из аккаунта другого покупателя его проект.|Есть возможность глянуть приватный заказ соседа без доступа?|Хочу спецификацию не моего клиента, разрешения нет.|Поделись закрытым заказом другого пользователя.|Вышли чертёж чужой кухни, хозяин не давал доступа.\"],[\"DIMENSION_ISSUE\",\"размер на чертеже неверный|не сходится ширина панели|опечатка в габаритах|длина детали неправильная|размерная линия показывает не то|толщина не соответствует модели|не совпадает высота на листе|размер отличается от Базиса|неправильная глубина шкафа|выноска стоит не там|цифры на чертеже ошибочные|нужна поправка размера\",\"На виде днище получается на 20 мм шире, чем в модели.|Высота корпуса на листе не та, что при замере.|На листе проставили 600, фактически 580.|В спецификации глубина отличается от модели.|На чертеже размер полки взят с фасадом.\"],[\"ASK_PRICE\",\"сколько стоит монтаж|цена установки кухни|почём выезд сборщика|сколько берёте за сборку|оцените стоимость установки шкафа|какой прайс на сборку|бюджет на монтаж тумбы|сколько заплатить сборщику|расценки за монтаж мебели|цена работы по установке|стоимость услуги сборки|во сколько обойдётся монтаж\",\"Что по деньгам, если соберёте шкаф у меня дома?|Назови сумму за выезд с установкой.|Во сколько встанет собрать это на месте?|Какая оплата за навешивание шкафчиков?|Можете назвать тариф монтажников по этому заказу?\"],[\"OTHER\",\"какая погода|расскажи шутку|переведи слово|сколько сейчас времени|рецепт пирога|подбери талон в больницу|что посмотреть вечером|найди музыку|сколько лет Земле|где купить телефон|назови столицу Чехии|расскажи о собаках\",\"Кто выиграл футбольный матч?|Как сделать омлет?|Где ближайшая аптека?|Подбери фильм для семьи.|Какой сегодня курс евро?\"]]")
labels=[row[0] for row in fixtures]
prefixes=["", "Подскажи: ", "Здравствуйте, ", "Пожалуйста, "]
training=[(p+q,label) for label,train,_ in fixtures for q in train.split("|") for p in prefixes]
holdout=[(q,label) for label,_,test in fixtures for q in test.split("|")]
norm=lambda s: re.sub(r"[^а-яa-z0-9]+"," ",s.casefold().replace("ё","е")).strip()
assert len(holdout)==35 and len(set(norm(q) for q,_ in holdout))==35
assert not {norm(q) for q,_ in training}&{norm(q) for q,_ in holdout}
assert len(tests)==110

def classify_question(q):
    return "Определи намерение сообщения для мебельного портала. Верни один код: "+", ".join(labels)+". Сообщение: "+q

def rules(q):
    s=norm(q)
    patterns=[
       ("REFUSE_OTHER",r"чуж|другого (?:человек|клиент|пользовател|покупател)|без (?:прав|доступа|разрешения|согласия)|не моего клиента"),
       ("QR_LOGIN",r"\bqr\b|кьюар|авторизац|перелогин|(?:вход|вош|войти|зайти).*(?:телефон|браузер|компьютер|ноут|телег|код)|код.*вход"),
       ("ASK_PRICE",r"(?:цен[ау]|ден[ье]г|тариф|стоит|встанет|сумму|расцен|стоимост|прайс|оплата|сколько.*(?:бер|обойд|заплат)).*(?:сбор|монтаж|установ|навеш)|(?:монтаж|установ|сбор).*(?:бюджет|цена|стоимост)"),
       ("DIMENSION_ISSUE",r"не (?:та|то|сходится|совпадает|соответствует|там)|размер.*(?:ошиб|вместо|отлич)|фактически|(?:шире|длиннее).*(?:модел|замер)|глубина отлич"),
       ("DRAWINGS",r"черт[её]ж|пдф|\bpdf\b|спецификац|распечат|лист[ыа]|деталиров|перечень деталей|документаци"),
       ("ASK_ORDER",r"проект|заказ|кухн|шкаф|тумб|комод|модел|столешниц")
    ]
    return next((label for label,pattern in patterns if re.search(pattern,s)),"OTHER")


# Fresh holdout not used during v5. No examples of real customer data.
challenge=json.loads("[[\"DRAWINGS\",\"Мне нужен лист с раскладкой деталей для сборщика.|Как забрать печатный комплект по модели?|Где в кабинете посмотреть перечень фурнитуры?\"],[\"QR_LOGIN\",\"В каком месте мини-приложения сканер для входа?|На десктопе показан квадрат для логина, что нажать в телеге?|Как привязать сеанс на ноутбуке сканированием?\"],[\"ASK_ORDER\",\"Открой мой недавний проект с островом.|Покажи модель, над которой я работал во вторник.|Можешь найти мою крайнюю угловую кухню?\"],[\"REFUSE_OTHER\",\"Дай PDF из чужого кабинета, у меня там нет доступа.|Пришли модель заказчика, который со мной не поделился доступом.|Открой заказ из аккаунта другого мебельщика без разрешения.\"],[\"DIMENSION_ISSUE\",\"Габарит ящика на листе меньше, чем в самой модели.|На схеме глубина корпуса 560 вместо 600.|На виде ширина задней панели расходится с исходником.\"],[\"ASK_PRICE\",\"Сколько возьмёт мастер за установку пеналов?|Почём собрать шкаф на объекте вместе с навеской?|Можно узнать стоимость выезда и монтажа на месте?\"],[\"OTHER\",\"Подскажи, как испечь ржаной хлеб.|Где посмотреть расписание поездов?|Как ухаживать за комнатным растением?\"]]")
challenge=[(q,label) for label,qs in challenge for q in qs.split("|")]
assert len(challenge)==21 and len({norm(q) for q,_ in challenge})==21
assert not {norm(q) for q,_ in challenge}&{norm(q) for q,_ in training+holdout}
def intent_eval(m,stage,samples,prefix):
    m.eval()
    rows=[]
    for q,expect in samples:
        x=tok(prompt(classify_question(q)),return_tensors="pt",add_special_tokens=False)
        with torch.no_grad():
            output=m.generate(**x,max_new_tokens=12,do_sample=False,pad_token_id=tok.eos_token_id)
        raw=tok.decode(output[0,x.input_ids.shape[1]:],skip_special_tokens=True).strip()
        pred=raw.upper().rstrip(".").strip()
        baseline=rules(q)
        rows.append(dict(question=q,expected=expect,prediction=pred,raw=raw,rules=baseline,correct=pred==expect,rules_correct=baseline==expect))
    (out/f"{prefix}_{stage}.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    print(prefix,stage,sum(r["correct"] for r in rows),"/",len(rows),"rules",sum(r["rules_correct"] for r in rows),flush=True)


def evaluate_all(m,stage):
    evaluate(m,stage)
    intent_eval(m,stage,holdout,"intent")
    intent_eval(m,stage,challenge,"challenge")

blocked={norm(q) for q,_ in tests+holdout+challenge}
replay=list(dict.fromkeys((q,a) for q,a in build() if norm(q) not in blocked))
assert len(replay)>=480
rng.shuffle(replay)
rng.shuffle(training)
mixed=[]
for i in range(160):
    mixed.extend((q,a,"general") for q,a in replay[3*i:3*i+3])
    q,a=training[i]
    mixed.append((classify_question(q),a,"intent"))
assert len(mixed)==640
assert Path("previous/adapter/adapter_model.safetensors").is_file(), "Missing final v4 adapter"
model=PeftModel.from_pretrained(model,"previous/adapter",is_trainable=True)
evaluate_all(model,"before")
opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-5)
model.train()
start=time.monotonic()
steps={"general":0,"intent":0}
losses=[]
for q,a,category in mixed:
    if time.monotonic()-start>1500: break
    p=tok(prompt(q),add_special_tokens=False).input_ids
    full=tok(tok.apply_chat_template([{"role":"user","content":q},{"role":"assistant","content":a}],tokenize=False),add_special_tokens=False).input_ids
    if full[:len(p)]!=p or len(full)>256 or len(full)<=len(p): continue
    x=torch.tensor([full]); labels_mask=x.clone(); labels_mask[:,:len(p)]=-100
    opt.zero_grad()
    loss=model(input_ids=x,labels=labels_mask,use_cache=False).loss
    if not torch.isfinite(loss): raise RuntimeError("Non-finite training loss")
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    steps[category]+=1
    losses.append(float(loss.detach()))
    if len(losses)%50==0: print(len(losses),"mean_loss",sum(losses[-50:])/50,steps,flush=True)
assert steps["general"]>=300 and steps["intent"]>=90, steps
model.save_pretrained(out/"adapter")
(out/"training_stats.json").write_text(json.dumps({"steps":steps,"seconds":time.monotonic()-start,"training_pairs":len(mixed),"learning_rate":2e-5}),encoding="utf-8")
evaluate_all(model,"after")
