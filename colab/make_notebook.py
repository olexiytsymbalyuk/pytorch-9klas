#!/usr/bin/env python3
"""Генератор зошита Google Colab «PyTorch для 9 класу».

Запуск:  python make_notebook.py
Результат: pytorch_9klas.ipynb поруч зі скриптом (без збережених виводів).

Правила для тексту клітинок у цьому файлі:
  * код клітинок — у «сирих» рядках r\"\"\"...\"\"\" (щоб "\\n" лишався "\\n");
  * усередині коду клітинок немає потрійних подвійних лапок (замість docstring — коментарі).
"""
from pathlib import Path
from textwrap import dedent

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).with_name("pytorch_9klas.ipynb")

cells = []


def md(cell_id, text):
    cell = new_markdown_cell(dedent(text).strip("\n"))
    cell["id"] = cell_id
    cells.append(cell)


def code(cell_id, text):
    cell = new_code_cell(dedent(text).strip("\n"))
    cell["id"] = cell_id
    cells.append(cell)


# =====================================================================
# 0. Вступ
# =====================================================================
md("intro-title", r"""
# PyTorch для 9 класу
### Навчаємо комп'ютер розпізнавати цифри

Сьогодні ти зробиш те, на чому тримається сучасний штучний інтелект: **навчиш нейромережу**. Спочатку — найпростішу, з одним «нейроном», а наприкінці — таку, що читає цифри, намальовані **твоєю рукою**.

**PyTorch** — це набір готових інструментів для Python, за допомогою яких створюють нейромережі. Ним користуються і початківці, і великі компанії.
""")

md("intro-colab", r"""
## Як користуватися цим зошитом

Зошит складається з **клітинок**: одні з текстом (як ця), інші з кодом (біля них є кнопка ▶).

* Запустити клітинку з кодом: натисни ▶ ліворуч від неї або **Shift + Enter** (клітинка запуститься, а курсор перейде до наступної).
* Йди **по порядку, зверху вниз**: кожна клітинка користується тим, що зробили попередні.
* Можна запустити все одразу: меню **Runtime → Run all** (в українському інтерфейсі: «Середовище виконання → Запустити все»).
* Щось пішло не так? Меню **Runtime → Restart session and run all** — і все почнеться з чистого аркуша.
* Змінювати код і пробувати — не страшно: найгірше, що може статися, — з'явиться повідомлення про помилку, і ти просто запустиш усе спочатку. Це найкращий спосіб вчитися!
* Хочеш залишити собі копію зі своїми змінами: **File → Save a copy in Drive**.
""")

md("intro-plan", r"""
## Що ми зробимо сьогодні

1. **Тензори** — як комп'ютер зберігає числа й картинки.
2. **Один нейрон** — навчимо його переводити градуси Цельсія у Фаренгейти (формулу йому не скажемо!).
3. **Цикл навчання** — «рецепт» з 4 кроків, однаковий для будь-якої нейромережі. Тут можна гратися й ламати.
4. **Нейромережа для цифр** — навчимо її читати цифри (приблизно за хвилину).
5. **Твоя цифра** — малюєш мишкою, мережа вгадує.

А наприкінці — промт для ШІ-репетитора, який допоможе розібратися в коді.
""")

code("setup", r"""
# Підключаємо потрібні інструменти (вони називаються бібліотеками)
import math
import torch                      # сам PyTorch
from torch import nn              # «цеглинки» для нейромереж
import matplotlib.pyplot as plt   # малювання графіків і картинок

torch.manual_seed(0)              # щоб у всіх випадкові числа були однакові
print("PyTorch версії", torch.__version__, "- усе працює, можна починати!")
""")

# =====================================================================
# 1. Тензори
# =====================================================================
md("t1-intro", r"""
## Крок 1. Тензори — числа в коробках

Комп'ютер працює лише з числами. PyTorch зберігає їх у «коробках», які називаються **тензорами**. Коробка буває різна: з одним числом, зі списком чисел або з цілою таблицею.
""")

code("t1-make", r"""
# Три види «коробок» з числами
one_number = torch.tensor(7)                  # одне число
numbers = torch.tensor([1, 2, 3])             # список чисел
table = torch.tensor([[1, 2, 3],
                      [4, 5, 6]])             # таблиця: 2 рядки, 3 стовпчики

print("Одне число:", one_number)
print("Список:", numbers)
print("Таблиця:\n", table)
""")

md("t1-shape-md", r"""
`.shape` («форма») показує розмір коробки: скільки в ній рядків і стовпчиків.
""")

code("t1-shape", r"""
print("Одне число:", one_number.shape)   # [] — порожньо: це просто одне число
print("Список:", numbers.shape)          # [3] — три числа в одному рядку
print("Таблиця:", table.shape)           # [2, 3] — 2 рядки по 3 числа
""")

md("t1-math-md", r"""
З тензорами можна рахувати так само, як з числами. А найкраще те, що PyTorch виконує дію **одразу з усіма числами в коробці**.
""")

code("t1-math", r"""
a = torch.tensor([1, 2, 3])
b = torch.tensor([10, 20, 30])

print("a + b =", a + b)    # додає числа парами: 1+10, 2+20, 3+30
print("a * 2 =", a * 2)    # множить кожне число на 2
print("a * b =", a * b)    # множить пари: 1*10, 2*20, 3*30
""")

md("t1-mnist-md", r"""
### А що таке картинка?

Подивимось на цифру з великого набору **MNIST** — це 70 000 цифр, які колись написали від руки люди. Завантаження триває кілька секунд (смужки з відсотками під клітинкою — це нормально).
""")

code("t1-mnist", r"""
from torchvision import datasets, transforms

# Завантажуємо набір MNIST (картинки перетворюємо на тензори)
train_data = datasets.MNIST("data", train=True, download=True, transform=transforms.ToTensor())
test_data = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())

image, label = train_data[0]     # беремо першу картинку і її «правильну відповідь»
print("Розмір тензора-картинки:", image.shape)   # 1 колір (чорно-біле) × 28 рядків × 28 стовпчиків
print("На картинці цифра:", label)
""")

code("t1-picture", r"""
plt.figure(figsize=(3, 3))
plt.imshow(image[0], cmap="gray")    # image[0] — це таблиця 28×28
plt.title(f"Так бачимо це ми: цифра {label}")
plt.axis("off")
plt.show()
""")

code("t1-numbers", r"""
# А так бачить та сама картинка комп'ютер: таблиця чисел.
# 0 — чорний (ставимо крапку), 9 — найяскравіший білий.
brightness = (image[0] * 9).round().int()     # яскравість від 0 до 1 → число від 0 до 9
for line in brightness.tolist():
    print(" ".join(str(n) if n > 0 else "." for n in line))
""")

md("t1-end", r"""
**Для мережі картинка — це просто тензор чисел.** Таблиця 28 × 28 = 784 числа: чим число більше, тим яскравіший піксель. Усе, що далі робитиме мережа, — це арифметика з такими таблицями.
""")

# =====================================================================
# 2. Один нейрон
# =====================================================================
md("t2-intro", r"""
## Крок 2. Один нейрон

**Нейрон** — найпростіша «машинка»: бере число `x`, множить його на число `w` (його називають «вага») і додає число `b` («зсув»):

**y = w · x + b**

Наприклад, при `w = 2` і `b = 1` для `x = 3` нейрон відповість `y = 2 · 3 + 1 = 7`.

Спочатку `w` і `b` у нейрона — випадкові, тож він помиляється. **Навчання — це підбір правильних `w` і `b`.**
""")

md("t2-task", r"""
**Завдання.** Нейрон не знає, що таке градуси Фаренгейта. Ми покажемо йому лише кілька прикладів «Цельсій → Фаренгейт», а формулу `F = 1.8 · C + 32` йому **не скажемо**. Чи здогадається він сам?
""")

code("t2-data", r"""
# Приклади для навчання: температура в °C і правильна відповідь у °F
celsius = torch.tensor([[-40.], [-10.], [0.], [8.], [22.], [37.]])
fahrenheit = torch.tensor([[-40.], [14.], [32.], [46.4], [71.6], [98.6]])
# (кожен приклад — окремий рядок: так зручно для PyTorch)

print(f"Один із прикладів: 37 °C = {fahrenheit[5].item():.1f} °F")
""")

code("t2-helper", r"""
# Допоміжна функція для малювання (розбиратися в ній не обов'язково)
def draw_neuron(neuron, title):
    with torch.no_grad():
        line_x = torch.tensor([[-50.], [50.]])
        plt.plot(line_x, neuron(line_x), color="tab:red", label="відповіді нейрона")
    plt.scatter(celsius, fahrenheit, color="tab:blue", zorder=3, label="правильні приклади")
    plt.xlabel("градуси Цельсія")
    plt.ylabel("градуси Фаренгейта")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()
""")

md("t2-random-md", r"""
Створимо нейрон з **випадковими** `w` і `b` — і подивимось, як він помиляється.
""")

code("t2-random", r"""
neuron = nn.Linear(1, 1)    # один нейрон: на вході 1 число (x), на виході 1 число (y)

print(f"Випадкові числа:  w = {neuron.weight.item():.2f},  b = {neuron.bias.item():.2f}\n")
for c, f in zip(celsius, fahrenheit):
    guess = neuron(c).item()
    print(f"{c.item():6.1f} °C   правильно: {f.item():6.1f} °F   нейрон здогадався: {guess:6.1f} °F")

draw_neuron(neuron, "До навчання: нейрон гадає навмання")
""")

md("t2-judge", r"""
Щоб знати, наскільки нейрон помиляється, потрібен **суддя**. Наш суддя (`MSELoss`) порівнює відповіді нейрона з правильними й видає одне число — **штраф**. Його ще називають **loss** («втрата»). Чим штраф більший, тим гірше нейрон вгадує.
""")

code("t2-loss", r"""
loss_fn = nn.MSELoss()                               # наш суддя

loss = loss_fn(neuron(celsius), fahrenheit)          # судимо відповіді нейрона
print("Штраф від судді (loss):", round(loss.item(), 1))
""")

md("t2-coach", r"""
А ще потрібен **тренер** (у коді він називається `optimizer`). Він знає, у який бік і наскільки трохи зрушити `w` та `b`, щоб штраф став меншим. Тренер робить кроки, а `lr` — це розмір його кроку (від англ. *learning rate*, «швидкість навчання»).

Один повний «круг» навчання — нейрон вгадав, суддя оцінив, тренер підправив — називається **епохою**. Зробимо 5000 епох: для одного нейрона це триватиме менше секунди.
""")

code("t2-train", r"""
optimizer = torch.optim.SGD(neuron.parameters(), lr=0.001)   # тренер; lr — розмір його кроку
epochs = 5000                                                # скільки разів повторити «круг»
losses = []                                                  # тут запишемо штрафи для графіка

for epoch in range(1, epochs + 1):
    guess = neuron(celsius)               # 1. нейрон вгадує
    loss = loss_fn(guess, fahrenheit)     # 2. суддя рахує помилку
    optimizer.zero_grad()                 #    (стираємо записи з минулого кола)
    loss.backward()                       # 3. шукаємо, які числа (w і b) винні
    optimizer.step()                      # 4. тренер трохи їх підправляє

    losses.append(loss.item())
    if epoch % 500 == 0:                  # раз на 500 епох показуємо, що відбувається
        print(f"епоха {epoch:4d}:  w = {neuron.weight.item():.3f},  b = {neuron.bias.item():.3f},  штраф = {loss.item():.4f}")
""")

code("t2-after", r"""
draw_neuron(neuron, "Після навчання: лінія проходить через усі точки")
""")

code("t2-curve", r"""
plt.plot(losses)
plt.yscale("log")        # «стиснута» шкала: так видно і великі, і крихітні штрафи
plt.xlabel("епоха")
plt.ylabel("штраф (loss)")
plt.title("Штраф падає: нейрон вчиться")
plt.grid(alpha=0.3)
plt.show()
""")

md("t2-what", r"""
### Що вивчила мережа?

Подивимось на числа `w` і `b`, які підібрав нейрон, і порівняємо їх зі справжньою формулою.
""")

code("t2-result", r"""
w = neuron.weight.item()
b = neuron.bias.item()
print(f"Нейрон вивчив:     F = {w:.2f} · C + {b:.2f}")
print("Справжня формула:  F = 1.80 · C + 32.00")

# Перевірка на новому прикладі, якого нейрон ніколи не бачив
boiling = neuron(torch.tensor([[100.]])).item()
print(f"\n100 °C нейрон переводить у {boiling:.1f} °F  (вода кипить при 212 °F)")
""")

md("t2-end", r"""
Ніхто не казав нейрону формулу — він **сам її відкрив** із шести прикладів! Так працює машинне навчання: ми показуємо приклади, а мережа сама шукає закономірність.
""")

# =====================================================================
# 3. Цикл навчання
# =====================================================================
md("t3-intro", r"""
## Крок 3. Цикл навчання — рецепт для будь-якої мережі

Те, що ти щойно запустив, — це **цикл навчання**. За тим самим рецептом вчиться і наш нейрон, і мережа для цифр, і навіть величезні ШІ. Щоразу — те саме коло з чотирьох кроків:

```
   1. мережа вгадує
          ↓
   2. суддя рахує помилку
          ↓
   3. шукаємо, які числа винні   (loss.backward)
          ↓
   4. тренер трохи їх підправляє (optimizer.step)
          ↓
   ...і знову з кроку 1, багато-багато разів
```

Рядок `optimizer.zero_grad()` — це просто прибирання: стираємо записи з минулого кола, щоб вони не змішалися з новими.
""")

code("t3-loop", r"""
# ===== Грайся з цими двома числами, а потім запускай клітинку знову =====
lr = 0.001       # розмір кроку тренера
epochs = 5000    # скільки кіл навчання зробити
# =========================================================================

torch.manual_seed(1)                                       # щоб випадковий старт щоразу був однаковий
neuron = nn.Linear(1, 1)                                   # новий нейрон з випадковими w і b
loss_fn = nn.MSELoss()                                     # суддя
optimizer = torch.optim.SGD(neuron.parameters(), lr=lr)    # тренер

losses = []
for epoch in range(epochs):
    guess = neuron(celsius)               # 1. мережа вгадує
    loss = loss_fn(guess, fahrenheit)     # 2. суддя рахує помилку
    optimizer.zero_grad()                 #    (прибираємо записи з минулого кола)
    loss.backward()                       # 3. шукаємо, які числа винні
    optimizer.step()                      # 4. тренер трохи їх підправляє
    losses.append(loss.item())

print(f"Нейрон вивчив:  F = {neuron.weight.item():.2f} · C + {neuron.bias.item():.2f}   (треба: 1.80 · C + 32.00)")
print(f"Останній штраф від судді: {losses[-1]:.4g}")

if math.isnan(losses[-1]):
    print("Штраф став nan («не число»): кроки були такі великі, що числа «вибухнули».")
else:
    plt.plot(losses)
    plt.yscale("log")
    plt.xlabel("епоха")
    plt.ylabel("штраф (loss)")
    plt.title(f"lr = {lr}, епох: {epochs}")
    plt.grid(alpha=0.3)
    plt.show()
""")

md("t3-try", r"""
### Спробуй зламати!

Змінюй `lr` та `epochs` у клітинці вище й запускай її знову (**Shift + Enter**). Спершу **вгадай**, що станеться, і тільки потім перевір.

1. `lr = 0.00001` — тренер робить крихітні кроки. Що буде зі штрафом після 5000 епох?
2. `lr = 1` — тренер робить величезні кроки. Що станеться з числами? (`nan` означає «не число»: числа стали такими величезними, що комп'ютер здався.)
3. `epochs = 100` — що буде, якщо дати тренеру замало кіл?
4. `epochs = 20000` — чи стане результат ще кращим? Скільки часу це забере?
5. **Виклик.** З `lr = 0.001` усе працює, а з `lr = 0.002` — уже ні. Знайди найбільший `lr`, при якому нейрон ще вчиться (шукай десь між цими числами).
6. **Інший тренер.** Заміни в клітинці `SGD` на `Adam` (тобто `torch.optim.Adam(...)`) і знову постав `lr = 1`. Несподівано, правда? Adam — «розумніший тренер»: він сам підлаштовує розмір кроків. Саме його ми візьмемо в наступному кроці.
""")

# =====================================================================
# 4. Нейромережа для цифр
# =====================================================================
md("t4-intro", r"""
## Крок 4. Нейромережа, що читає цифри

Одного нейрона для цифр замало — потрібна ціла мережа з **шарів**. Ми зберемо маленьку **згорткову мережу** (її скорочено називають CNN). Її перші шари працюють як «очі»: шукають на картинці короткі лінії, кути, дуги. Останній шар «ухвалює рішення»: ставить 10 оцінок — по одній для кожної цифри від 0 до 9. Яка оцінка найбільша — ту цифру мережа й називає.

Навчатимемо її тим самим циклом із кроку 3. Різниця лише в розмірі: підбирати доведеться не 2 числа, а майже 10 000.
""")

code("t4-data", r"""
from torch.utils.data import DataLoader

# MNIST знову, але тепер яскравість трохи «зсунута» (нормалізація): мережі так легше вчитися
MEAN, STD = 0.1307, 0.3081
transform = transforms.Compose([
    transforms.ToTensor(),                   # картинка → тензор
    transforms.Normalize((MEAN,), (STD,)),   # зручніші числа
])
train_data = datasets.MNIST("data", train=True, download=True, transform=transform)
test_data = datasets.MNIST("data", train=False, download=True, transform=transform)

# Картинки подаємо мережі порціями по 64 штуки — так швидше, ніж по одній
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

print("Для навчання:", len(train_data), "картинок")
print("Для іспиту:  ", len(test_data), "картинок (мережа їх не побачить, поки вчиться)")
""")

code("t4-model", r"""
torch.manual_seed(0)

model = nn.Sequential(                           # шари йдуть один за одним
    nn.Conv2d(1, 8, kernel_size=3, padding=1),   # «очі» №1: шукають прості лінії
    nn.ReLU(),                                   # залишає лише важливі сигнали
    nn.MaxPool2d(2),                             # зменшує картинку вдвічі
    nn.Conv2d(8, 16, kernel_size=3, padding=1),  # «очі» №2: складають лінії у фігури
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),                                # розгортає таблицю в один довгий рядок
    nn.Linear(16 * 7 * 7, 10),                   # рішення: 10 оцінок, по одній на кожну цифру
)

n_numbers = sum(p.numel() for p in model.parameters())
print(f"У цій мережі {n_numbers} чисел, які треба підібрати (в нейрона з кроку 2 їх було 2!)")
""")

md("t4-train-md", r"""
Тепер — той самий цикл із чотирьох кроків. Суддя тут інший (`CrossEntropyLoss` — він вміє оцінювати відповіді «обери одну з 10 цифр»), а тренер — розумніший **Adam**. Мережа побачить усі 60 000 картинок двічі (2 епохи). Це триватиме близько хвилини, у цей час друкуватиметься, як змінюється штраф.
""")

code("t4-train", r"""
import time

loss_fn = nn.CrossEntropyLoss()                               # суддя для відповідей «одна з 10»
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)    # тренер Adam
epochs = 2

start = time.time()
for epoch in range(1, epochs + 1):
    for i, (images, labels) in enumerate(train_loader):       # беремо порцію з 64 картинок
        guess = model(images)                  # 1. мережа вгадує
        loss = loss_fn(guess, labels)          # 2. суддя рахує помилку
        optimizer.zero_grad()                  #    (прибираємо старі записи)
        loss.backward()                        # 3. шукаємо, які числа винні
        optimizer.step()                       # 4. тренер трохи їх підправляє

        if (i + 1) % 200 == 0:
            print(f"епоха {epoch}, порція {i + 1:3d} з {len(train_loader)}:  штраф = {loss.item():.3f}")

print(f"\nГотово! Навчання зайняло {time.time() - start:.0f} с")
""")

md("t4-exam-md", r"""
### Іспит

Перевіримо мережу на 10 000 нових картинок, яких вона ніколи не бачила, — чесний іспит.
""")

code("t4-exam", r"""
# Беремо всі іспитові картинки одним махом
test_images, test_labels = next(iter(DataLoader(test_data, batch_size=10000)))

with torch.no_grad():                        # на іспиті мережа не вчиться, а лише відповідає
    scores = model(test_images)              # 10 оцінок для кожної картинки
    test_pred = scores.argmax(dim=1)         # номер найбільшої оцінки — це відповідь мережі

accuracy = (test_pred == test_labels).float().mean().item()
print(f"Мережа правильно прочитала {accuracy * 100:.1f}% цифр, яких ніколи не бачила!")
""")

code("t4-grid", r"""
# Перші 10 іспитових картинок: що сказала мережа? (зелений — правильно, червоний — помилка)
fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
for ax, img, true, pred in zip(axes.flat, test_images, test_labels, test_pred):
    ax.imshow(img[0], cmap="gray")
    ax.set_title(f"мережа каже: {pred.item()}", color="green" if pred == true else "red")
    ax.axis("off")
plt.tight_layout()
plt.show()
""")

md("t4-mistakes-md", r"""
Мережа не ідеальна. Подивимось, де вона помиляється.
""")

code("t4-mistakes", r"""
wrong = (test_pred != test_labels).nonzero().flatten()    # номери картинок, де мережа помилилась
print(f"Помилок: {len(wrong)} з {len(test_labels)}. Ось перші 10:")

fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
for ax, i in zip(axes.flat, wrong[:10]):
    ax.imshow(test_images[i][0], cmap="gray")
    ax.set_title(f"справді {test_labels[i].item()}, мережа: {test_pred[i].item()}", color="red", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.show()
""")

md("t4-end", r"""
Подивись уважно: деякі з цих цифр і **людині** важко прочитати. Мережа помиляється не від «дурості», а тому, що вчилася лише на прикладах, — як і ми.
""")

# =====================================================================
# 5. Намалюй свою цифру
# =====================================================================
md("t5-intro", r"""
## Крок 5. Намалюй свою цифру

А тепер найцікавіше! Нижче з'явиться біле поле. **Намалюй мишкою** (або пальцем, якщо екран сенсорний) одну цифру від 0 до 9 — **велику, на все поле, товстою лінією** — і натисни **«Готово»**. Мережа спробує вгадати, що ти написав.

Якщо ти запустив усе через «Run all», Colab зачекає на клітинці з полотном, поки ти намалюєш цифру й натиснеш «Готово».

Спершу запусти клітинку-«перекладача»: вона перетворює твій малюнок на таку саму таблицю 28 × 28, на якій вчилася мережа (біла цифра на чорному, по центру). Розбиратися в ній не обов'язково.
""")

code("t5-prepare", r"""
import base64
import io
import numpy as np
from PIL import Image


def drawing_to_tensor(data_url):
    # Перетворює малюнок із браузера на тензор 1×1×28×28, схожий на цифри з MNIST.

    # 1. «Розпаковуємо» малюнок: він прийшов як довгий текст "data:image/png;base64,..."
    raw = base64.b64decode(data_url.split(",")[1])
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")             # прозорі місця робимо білими
    img = Image.alpha_composite(white, img).convert("L")     # і переходимо на чорно-біле
    a = np.asarray(img, dtype=np.float32) / 255

    # 2. У MNIST цифра біла на чорному фоні. Якщо в нас навпаки — перевертаємо
    if a.mean() > 0.5:
        a = 1 - a

    # 3. Знаходимо цифру й відрізаємо зайве навколо неї
    ys, xs = np.where(a > 0.2)
    if len(ys) == 0:
        return None                                           # малюнок порожній
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    a = a / a.max()

    # 4. Зменшуємо так, щоб довша сторона цифри була 20 пікселів (як у MNIST)
    h, w = a.shape
    k = 20 / max(h, w)
    size = (max(1, round(w * k)), max(1, round(h * k)))       # (ширина, висота)
    small = Image.fromarray((a * 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)
    small = np.asarray(small, dtype=np.float32) / 255

    # 5. Кладемо в поле 28×28 так, щоб «центр ваги» цифри опинився посередині поля
    sh, sw = small.shape
    rows, cols = np.indices(small.shape)
    cy = (rows * small).sum() / small.sum()
    cx = (cols * small).sum() / small.sum()
    top = int(np.clip(round(14 - cy), 0, 28 - sh))
    left = int(np.clip(round(14 - cx), 0, 28 - sw))
    field = np.zeros((28, 28), dtype=np.float32)
    field[top:top + sh, left:left + sw] = small

    # 6. Така сама нормалізація, як під час навчання
    x = (field - MEAN) / STD
    return torch.from_numpy(x).reshape(1, 1, 28, 28)
""")

code("t5-canvas", r"""
from IPython.display import display, Javascript

# Маленька програма на JavaScript: біле поле, в якому можна малювати мишкою чи пальцем.
CANVAS_JS = r'''
async function drawDigit() {
  const SIZE = 280;

  const box = document.createElement('div');
  box.style.cssText = 'font-family: sans-serif; background: #f2f2f2; color: #111; padding: 12px; border-radius: 8px; display: inline-block;';

  const hint = document.createElement('p');
  hint.textContent = 'Намалюй одну цифру: велику, на все поле, товстою лінією.';
  hint.style.cssText = 'margin: 0 0 8px 0; font-size: 16px;';

  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  canvas.style.cssText = 'border: 3px solid #444; border-radius: 6px; background: #fff; display: block; cursor: crosshair; touch-action: none;';
  const ctx = canvas.getContext('2d');
  ctx.lineWidth = 22;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  function clearCanvas() {
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, SIZE, SIZE);
  }
  clearCanvas();

  function point(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * SIZE / r.width, (e.clientY - r.top) * SIZE / r.height];
  }

  let drawing = false;
  let last = null;

  canvas.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    drawing = true;
    last = point(e);
    try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
    ctx.fillStyle = '#000';
    ctx.beginPath();
    ctx.arc(last[0], last[1], ctx.lineWidth / 2, 0, 2 * Math.PI);
    ctx.fill();
  });

  canvas.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    e.preventDefault();
    const p = point(e);
    ctx.strokeStyle = '#000';
    ctx.beginPath();
    ctx.moveTo(last[0], last[1]);
    ctx.lineTo(p[0], p[1]);
    ctx.stroke();
    last = p;
  });

  function stop() { drawing = false; }
  canvas.addEventListener('pointerup', stop);
  canvas.addEventListener('pointercancel', stop);
  canvas.addEventListener('pointerleave', stop);

  const clearBtn = document.createElement('button');
  clearBtn.textContent = 'Стерти';
  clearBtn.onclick = clearCanvas;

  const doneBtn = document.createElement('button');
  doneBtn.textContent = 'Готово';

  for (const b of [clearBtn, doneBtn]) {
    b.style.cssText = 'font-size: 18px; padding: 8px 20px; margin: 10px 10px 0 0; cursor: pointer;';
  }

  box.appendChild(hint);
  box.appendChild(canvas);
  box.appendChild(clearBtn);
  box.appendChild(doneBtn);
  document.body.appendChild(box);

  function resize() {
    if (window.google && google.colab && google.colab.output) {
      google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
    }
  }
  resize();

  // чекаємо, поки учень натисне «Готово»
  await new Promise((resolve) => { doneBtn.onclick = resolve; });

  const data = canvas.toDataURL('image/png');
  box.textContent = 'Малюнок отримано. Дивись результат нижче.';
  resize();
  return data;
}
'''

data_url = None
try:
    from google.colab import output
except ImportError:
    print("Ця клітинка працює лише в Google Colab (там є «полотно» для малювання).")
    print("Відкрий цей зошит у Colab за посиланням від учителя.")
else:
    display(Javascript(CANVAS_JS))
    data_url = output.eval_js("drawDigit()")     # чекаємо, поки ти натиснеш «Готово»
""")

code("t5-predict", r"""
if data_url is None:
    print("Поки що немає малюнка. Намалюй цифру в клітинці вище (потрібен Google Colab).")
else:
    x = drawing_to_tensor(data_url)
    if x is None:
        print("Не бачу малюнка :( Запусти клітинку з полотном ще раз і намалюй цифру.")
    else:
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0] * 100    # 10 оцінок → відсотки
        guess = probs.argmax().item()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
        ax1.imshow(x[0, 0], cmap="gray")
        ax1.set_title("Так бачить твою цифру мережа (28×28)")
        ax1.axis("off")
        colors = ["tab:orange" if d == guess else "tab:blue" for d in range(10)]
        ax2.bar(range(10), probs.tolist(), color=colors)
        ax2.set_xticks(range(10))
        ax2.set_xlabel("цифра")
        ax2.set_ylabel("упевненість, %")
        ax2.set_title(f"Мережа думає: {guess}")
        plt.tight_layout()
        plt.show()
        print(f"Мережа вважає, що це цифра {guess} (упевненість {probs[guess]:.0f}%)")
""")

md("t5-end", r"""
Мережа вгадала? Чудово! Помилилася? Це теж цікаво: **чому?** Спробуй намалювати ту саму цифру інакше — більшою, меншою, з нахилом (щоб намалювати ще раз, запусти клітинку з полотном знову). Пам'ятай: мережа вчилася на цифрах, які колись написали люди в США, тож твій почерк може здатися їй незвичним.
""")

# =====================================================================
# 6. ШІ-репетитор
# =====================================================================
md("final-tutor", r"""
## Фінал: твій особистий ШІ-репетитор

Позаду шлях від одного нейрона до мережі, що читає твій почерк. Щоб закріпити знання, попроси ШІ (ChatGPT, Claude, Gemini чи інший) стати твоїм репетитором.

**Як це зробити:**

1. Скопіюй текст нижче й встав у чат зі ШІ.
2. Під ним встав код **циклу навчання** з кроку 3 (виділи клітинку з кодом, скопіюй і встав).
3. Відповідай на запитання ШІ **сам**, без підглядання — тоді це працює найкраще.

> Я учень 9 класу, вчу PyTorch. Поясни рядок за рядком цей код: для кожного рядка 1–2 простих речення і порівняння з життя. Без складних термінів, а якщо без терміна ніяк — поясни його. Потім постав мені 3 запитання, щоб перевірити, чи я зрозумів, і не кажи відповідей, доки я не спробую сам.

### Спитай далі

Коли розберешся з кодом, спитай ШІ:

1. Чому, якщо зробити `lr` занадто великим, штраф не зменшується, а росте? Поясни на прикладі спуску з гори в тумані.
2. Чим нейромережа для цифр з кроку 4 відрізняється від одного нейрона з кроку 2 і чому для картинок одного нейрона замало?
3. Що треба змінити в цьому коді, щоб мережа розпізнавала не цифри, а, наприклад, українські літери або малюнки котиків і собак?

**Браво! Сьогодні комп'ютер навчився читати цифри, а ти — навчати нейромережі.**
""")


# =====================================================================
# Збірка зошита
# =====================================================================
nb = new_notebook(cells=cells)
nb.metadata = {
    "colab": {
        "name": "PyTorch для 9 класу",
        "provenance": [],
        "toc_visible": True,
    },
    "kernelspec": {
        "name": "python3",
        "display_name": "Python 3",
    },
    "language_info": {
        "name": "python",
    },
}

nbformat.validate(nb)
nbformat.write(nb, OUT)
print(f"Записано {OUT} ({len(cells)} клітинок)")
