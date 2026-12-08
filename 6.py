
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
import os
import csv
import json
import math
import sqlite3
import re

folder=Path(__file__).resolve().parent
load_dotenv(folder/".env")
key=os.getenv("OPENAI_API_KEY")
if not key:
    raise SystemExit("Не знайдено API-ключ у файлі .env")

client=OpenAI(api_key=key)
model="gpt-4o-mini"
embedding_model="text-embedding-3-small"
categories=["силові тренування","кардіо","розтяжка","відновлення"]

documents={
"strength.txt":"Силові тренування розвивають силу м'язів. До них належать присідання з гантелями, випади, віджимання, підтягування та жим гантелей. М'язи працюють проти опору.",
"cardio.txt":"Кардіотренування розвивають витривалість. Приклади: біг, швидка ходьба, плавання, велосипед, танці та стрибки зі скакалкою.",
"stretching.txt":"Розтяжка розвиває гнучкість і рухливість. Приклади: нахили до носків, розтягування литок, статичне розтягування стегна та плавне утримання положення.",
"recovery.txt":"Відновлення потрібне після фізичних навантажень. До нього належать повноцінний сон, дні відпочинку, перерви між важкими тренуваннями та легка відновлювальна активність."
}

tests=[
("Людина виконує присідання з гантелями та випади.","силові тренування"),
("Спортсмен робить віджимання і жим гантелей.","силові тренування"),
("Дівчина бігає в парку та їздить на велосипеді.","кардіо"),
("На тренуванні виконують стрибки зі скакалкою і швидку ходьбу.","кардіо"),
("Людина виконує нахили до носків і розтягує литки.","розтяжка"),
("Після заняття виконують статичне розтягування м'язів стегна.","розтяжка"),
("Спортсмен спить достатньо годин і планує дні відпочинку.","відновлення"),
("Після важкого тренування людина робить перерву для відновлення.","відновлення")
]

examples=[
("Підтягування на турніку.","силові тренування"),
("Піднімання гантелей на біцепс.","силові тренування"),
("Плавання для розвитку витривалості.","кардіо"),
("Тривала їзда на велосипеді.","кардіо"),
("Розтягування грудних м'язів.","розтяжка"),
("Утримання положення для розтягування стегна.","розтяжка"),
("Повноцінний сон після тренування.","відновлення"),
("День відпочинку між заняттями.","відновлення")
]

instruction=(
"Визнач категорію фізичної активності. "
"Можливі категорії: силові тренування, кардіо, розтяжка, відновлення. "
"Поверни тільки одну точну назву категорії."
)

def chat(messages):
    response=client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=60
    )
    return (response.choices[0].message.content or "").strip()

def classify(answer):
    value=answer.lower().strip()
    value=re.sub(r"^(категорія|відповідь)\s*:\s*","",value)
    value=value.strip(" \n\t.,:;\"'`*")
    if value in categories:
        return value
    matches=re.findall(
        r"силові тренування|кардіо|розтяжка|відновлення",
        value
    )
    return matches[-1] if matches else "невизначено"

def embed(text):
    response=client.embeddings.create(
        model=embedding_model,
        input=text
    )
    return response.data[0].embedding

def similarity(a,b):
    dot=sum(x*y for x,y in zip(a,b))
    na=math.sqrt(sum(x*x for x in a))
    nb=math.sqrt(sum(y*y for y in b))
    return dot/(na*nb) if na and nb else 0

print("Завдання 1. Класифікація текстів про спорт і фітнес")
print("Кількість тестових прикладів:",len(tests))

docs=folder/"documents"
docs.mkdir(exist_ok=True)
for name,content in documents.items():
    (docs/name).write_text(content,encoding="utf-8")

print("\nЗавдання 2. Prompt Engineering")
print("\nЗавдання 3. RAG")

db=sqlite3.connect(folder/"vector_store.db")
db.execute("DROP TABLE IF EXISTS documents")
db.execute(
    "CREATE TABLE documents("
    "source TEXT, category TEXT, content TEXT, vector TEXT)"
)

mapping={
"strength.txt":"силові тренування",
"cardio.txt":"кардіо",
"stretching.txt":"розтяжка",
"recovery.txt":"відновлення"
}

stored=[]
for name,content in documents.items():
    vector=embed(content)
    category=mapping[name]
    db.execute(
        "INSERT INTO documents VALUES(?,?,?,?)",
        (name,category,content,json.dumps(vector))
    )
    stored.append({
        "source":name,
        "category":category,
        "content":content,
        "vector":vector
    })
db.commit()

def retrieve(text):
    query_vector=embed(text)
    return sorted(
        stored,
        key=lambda x:similarity(query_vector,x["vector"]),
        reverse=True
    )[:2]

print("\nЗавдання 4. Імітація Fine-tuning через Few-shot")

few_messages=[
    {"role":"system","content":
     instruction+" Дотримуйся формату навчальних прикладів."}
]
for text,category in examples:
    few_messages.append({"role":"user","content":text})
    few_messages.append({"role":"assistant","content":category})

print("\nЗавдання 5. Порівняльний експеримент")

results=[]
for i,(text,correct) in enumerate(tests,1):
    prompt=classify(chat([
        {"role":"system","content":instruction},
        {"role":"user","content":text}
    ]))

    found=retrieve(text)
    context="\n\n".join(
        f"Джерело: {x['source']}\nКатегорія: {x['category']}\n"
        f"Опис: {x['content']}" for x in found
    )
    rag=classify(chat([
        {"role":"system","content":
         instruction+" Використовуй надані документи."},
        {"role":"user","content":
         "Контекст:\n"+context+"\n\nТекст:\n"+text}
    ]))

    few=classify(chat(
        few_messages+[{"role":"user","content":text}]
    ))

    row={
        "number":i,
        "text":text,
        "correct":correct,
        "prompt":prompt,
        "rag":rag,
        "few":few,
        "sources":", ".join(x["source"] for x in found)
    }
    results.append(row)

    print("\nПриклад",i)
    print("Текст:",text)
    print("Правильна відповідь:",correct)
    print("Prompt:",prompt)
    print("RAG:",rag)
    print("Імітація Fine-tuning:",few)
    print("Джерела:",row["sources"])

with open(folder/"results.csv","w",encoding="utf-8-sig",newline="") as f:
    writer=csv.writer(f)
    writer.writerow([
        "№","Текст","Правильна відповідь",
        "Prompt","RAG","Імітація Fine-tuning","Джерела"
    ])
    for row in results:
        writer.writerow([
            row["number"],row["text"],row["correct"],
            row["prompt"],row["rag"],row["few"],row["sources"]
        ])

def accuracy(column):
    correct=sum(row[column]==row["correct"] for row in results)
    return correct,round(correct/len(results)*100,2)

scores={
    "Prompt Engineering":accuracy("prompt"),
    "RAG":accuracy("rag"),
    "Імітація Fine-tuning":accuracy("few")
}

print("\nТочність підходів")
for name,(correct,percent) in scores.items():
    print(f"{name}: {correct}/{len(results)} = {percent}%")

print("\nЗавдання 6. Порівняння підходів")

def quality(percent):
    return max(1,min(5,round(1+4*percent/100)))

criteria={
"Якість результату":[quality(scores[x][1]) for x in scores],
"Простота реалізації":[5,2,4],
"Необхідні ресурси":[5,2,4],
"Швидкість підготовки":[5,2,4],
"Можливість роботи з новими даними":[3,5,3],
"Контроль результату":[3,5,4]
}

for name,values in criteria.items():
    print(name,values)

best=max(value[1] for value in scores.values())
winners=[name for name,value in scores.items() if value[1]==best]

print("\nЗавдання 7. Аналіз результатів")

analysis=[
"1. Найкраща точність: "+", ".join(winners)+f" ({best}%).",
"2. Найпростіший підхід — Prompt Engineering.",
"3. Найбільше ресурсів у цій реалізації потребує RAG.",
"4. Prompt достатній для простих задач із чіткими правилами.",
"5. RAG доцільний для роботи із зовнішніми документами.",
"6. Fine-tuning корисний для спеціалізованої адаптації моделі.",
"7. Складніший підхід не завжди дає кращий результат.",
f"8. Prompt: {scores['Prompt Engineering'][1]}%, "
f"Few-shot: {scores['Імітація Fine-tuning'][1]}%.",
"9. Для простої класифікації обрано Prompt Engineering."
]

for line in analysis:
    print(line)

print("\nЗавдання 8. Практичний вибір підходу")

situations=[
("Генератор рекламних текстів","Prompt Engineering",
 "Структуру можна задати інструкцією."),
("Чат-бот за внутрішньою документацією","RAG",
 "Інформацію потрібно знаходити в документах."),
("Специфічний стиль за великою кількістю прикладів",
 "Fine-tuning","Модель можна донавчити на прикладах.")
]

for situation,method,reason in situations:
    print(situation)
    print("Підхід:",method)
    print("Причина:",reason)

report=[
"# Лабораторна робота №6",
"Тема: Порівняння Prompt Engineering, RAG та Fine-tuning.",
"Предметна область: Спорт і фітнес.",
"Мета: Порівняти три способи адаптації LLM.",
"## Завдання 1. Класифікація текстів",
"Категорії: "+", ".join(categories),
"## Завдання 2. Prompt Engineering",
instruction,
"## Завдання 3. RAG",
"Використано чотири документи, embeddings, SQLite та векторний пошук.",
"## Завдання 4. Імітація Fine-tuning",
"Використано вісім Few-shot прикладів. Справжнє донавчання не проводилося.",
"## Завдання 5. Результати"
]

report.append(
    "| № | Текст | Правильна | Prompt | RAG | Few-shot |\n"
    "|---|---|---|---|---|---|"
)
for row in results:
    report.append(
        f"| {row['number']} | {row['text']} | {row['correct']} | "
        f"{row['prompt']} | {row['rag']} | {row['few']} |"
    )

report.append("## Точність")
for name,(correct,percent) in scores.items():
    report.append(f"{name}: {correct}/{len(results)} = {percent}%")

report.append("## Завдання 6. Порівняльна таблиця")
report.append(
    "| Критерій | Prompt | RAG | Few-shot |\n"
    "|---|---|---|---|"
)
for name,values in criteria.items():
    report.append(
        f"| {name} | {values[0]} | {values[1]} | {values[2]} |"
    )

report.append("## Завдання 7. Аналіз")
report.extend(analysis)

report.append("## Завдання 8. Практичні ситуації")
for situation,method,reason in situations:
    report.append(f"{situation}: {method}. {reason}")

report.append("## Висновок")
report.append(
    "Prompt Engineering простий у реалізації. "
    "RAG використовує зовнішні документи. "
    "Few-shot імітує адаптацію моделі на основі прикладів. "
    "Отримані результати дозволяють порівняти точність підходів "
    "на однакових тестових даних."
)

(folder/"README.md").write_text(
    "\n\n".join(report),encoding="utf-8"
)
(folder/"results.txt").write_text(
    "\n\n".join(report[12:]),encoding="utf-8"
)
(folder/".gitignore").write_text(
    ".env\n.venv/\nvenv/\n__pycache__/\n",encoding="utf-8"
)

db.close()
