import json, os, re, statistics, time
from pathlib import Path
from urllib.request import Request, urlopen

out=Path("results"); out.mkdir(exist_ok=True)
telemetry=[]
def generate(q,n):
    req=Request("http://127.0.0.1:18087/v1/chat/completions",
        data=json.dumps(dict(model="vikhr",messages=[{"role":"user","content":q}],
            temperature=0,top_p=1,top_k=1,repeat_penalty=1,max_tokens=n,
            cache_prompt=False,stream=False)).encode(),headers={"Content-Type":"application/json"})
    start=time.monotonic()
    with urlopen(req,timeout=60) as response:
        data=json.load(response)
    m=data["choices"][0]["message"]
    telemetry.append({"seconds":time.monotonic()-start,"completion_tokens":data["usage"]["completion_tokens"],
        "prompt_tokens":data["usage"]["prompt_tokens"],"timings":data.get("timings")})
    return (m["content"] or "").strip()

tests=[("Сколько будет 23 плюс 19? Ответь числом.","42"),("Назови столицу Италии.","Рим"),("Объясни, зачем нужен холодильник.","хран"),("What is 12 plus 15?","27"),("Перечисли числа от 1 до 10.","1, 2, 3, 4, 5, 6, 7, 8, 9, 10")]
for a in range(31,51):
    tests.extend([(f"Сложи {a} и 7.",str(a+7)),(f"Вычти 8 из {a}.",str(a-8)),(f"Умножь {a} на 2.",str(a*2))])
for w in ["берёза","океан","планета","собака","корабль","песок","кресло"]:
    tests.extend([(f"Напиши слово «{w}» заглавными буквами.",w.upper()),(f"Повтори только слово «{w}».",w),(f"Назови первую букву слова «{w}».",w[0]),(f"Сколько букв в слове «{w}»?",str(len(w))),(f"Назови последнюю букву слова «{w}».",w[-1])])
tests.extend([("What color is snow?","white"),("What is the opposite of hot?","cold"),("How many days are in a week?","7"),("Назови столицу Франции.","Париж"),("Как называется детёныш кошки?","котёнок"),("Какой прибор показывает время?","часы"),("Сколько минут в часе?","60"),("Какой цвет у снега?","белый"),("Что тяжелее: килограмм железа или килограмм ваты?","одинаково"),("Скажи по-русски hello.","привет")])
def evaluate(stage):
    rows=[]
    for q,expected in tests:
        answer=generate(q,48)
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
def intent_eval(stage,samples,prefix):
    rows=[]
    for q,expect in samples:
        raw=generate(classify_question(q),12)
        pred=raw.upper().rstrip(".").strip()
        baseline=rules(q)
        rows.append(dict(question=q,expected=expect,prediction=pred,raw=raw,rules=baseline,correct=pred==expect,rules_correct=baseline==expect))
    (out/f"{prefix}_{stage}.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    print(prefix,stage,sum(r["correct"] for r in rows),"/",len(rows),"rules",sum(r["rules_correct"] for r in rows),flush=True)


def evaluate_all(stage):
    evaluate(stage)
    intent_eval(stage,holdout,"intent")
    intent_eval(stage,challenge,"challenge")



evaluate_all("vikhr_05b")
assert len(telemetry)==166
pid=int(os.environ["LLAMA_BENCH_PID"])
status=Path(f"/proc/{pid}/status").read_text()
hwm=int(re.search(r"^VmHWM:\s+(\d+) kB",status,re.M).group(1))
cpu=next(x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name"))
rates=[float(t["timings"]["predicted_per_second"]) for t in telemetry if t["timings"] and t["timings"].get("predicted_per_second",0)>0]
latencies=sorted(t["seconds"] for t in telemetry)
details=dict(model="Vikhr-Qwen-2.5-0.5B-instruct-Q4_K_M.gguf",runtime="llama.cpp b8500",cpu=cpu,threads=2,context_tokens=1024,parallel=1,rss_peak_mib=hwm/1024,
    requests=len(telemetry),median_seconds=statistics.median(latencies),p95_seconds=latencies[157],
    median_decode_tok_per_s=statistics.median(rates) if rates else None)
(out/"benchmark.json").write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding="utf-8")
(out/"telemetry.json").write_text(json.dumps(telemetry,indent=2),encoding="utf-8")
print(json.dumps(details,ensure_ascii=False),flush=True)
