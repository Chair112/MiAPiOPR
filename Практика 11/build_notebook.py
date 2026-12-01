# -*- coding: utf-8 -*-
"""Собирает ноутбук practice11.ipynb (состязательные атаки)."""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Практика 11. Состязательные атаки на нейронные сети

**Цель:** понять, почему нейронную сеть легко обмануть, и на практике
реализовать метод быстрого знака градиента (FGSM): добавить к изображению
незаметное возмущение, из-за которого сеть уверенно называет другой класс.
Оценить, как сила возмущения и число шагов влияют на успех атаки.

**Задание:**
1. Загрузить обученную сеть VGG11 (ImageNet) и проверить её на обычном
   изображении.
2. Реализовать FGSM для направленной и ненаправленной атаки.
3. Подобрать параметры, при которых изображение выглядит нормально, а сеть
   ошибается.
4. Измерить долю успешных атак при разной силе возмущения ε.
5. Измерить влияние числа шагов атаки.
6. Привести примеры удачных и неудачных атак.
7. Ответить на вопросы и сформулировать выводы.

> **Отличия от методички.**
> 1. В методичке атака выполняется библиотекой CleverHans, которая ставится с
>    GitHub и тянет старые зависимости (в том числе TensorFlow 1.x). Здесь FGSM
>    реализован напрямую в PyTorch — это те же несколько строк, что и внутри
>    `fast_gradient_method`, но без лишних зависимостей и с полным контролем над
>    формулой.
> 2. Устаревший вызов `torch.hub.load('pytorch/vision:v0.10.0', 'vgg11',
>    pretrained=True)` заменён современным
>    `torchvision.models.vgg11(weights=VGG11_Weights.IMAGENET1K_V1)`. Названия
>    1000 классов берутся из `weights.meta["categories"]` — они гарантированно
>    соответствуют порядку выходов модели.
> 3. Изображение собаки скачивается один раз и кэшируется; для массового
>    эксперимента используется локальный набор Oxford Flowers 102, чтобы
>    результат не зависел от доступности интернета.
""")

md(r"""
## 1. Импорт библиотек и настройки
""")

code(r"""
import json
import os
import random
import time
import warnings
from pathlib import Path

os.environ.setdefault("TORCH_HOME", r"D:\ml_practices_env\data\torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import VGG11_Weights, vgg11

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA = Path(r"D:\ml_practices_env\data")
IMG_DIR = DATA / "images"
FLOWERS = DATA / "flowers102"
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
R = {}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

print("torch:", torch.__version__, "| устройство:", DEVICE)
""")

md(r"""
## 2. Модель VGG11

VGG11 — свёрточная сеть из 11 слоёв с весами, обученными на ImageNet (1000
классов). Она выдаёт логиты — ненормированные оценки классов; после softmax
они превращаются в вероятности. Сеть переводится в режим `eval()`, чтобы
dropout и batch normalization работали в режиме предсказания.
""")

code(r"""
weights = VGG11_Weights.IMAGENET1K_V1
model = vgg11(weights=weights).to(DEVICE).eval()
categories = weights.meta["categories"]

n_params = sum(p.numel() for p in model.parameters())
print("параметров:", f"{n_params:,}".replace(",", " "))
print("классов:", len(categories))
print("класс 434:", categories[434])

GOAL = categories.index("bath towel")
print("цель атаки:", GOAL, categories[GOAL])
R["model"] = {"name": "VGG11", "params": int(n_params),
              "classes": len(categories), "goal": int(GOAL),
              "goal_name": categories[GOAL]}
""")

md(r"""
## 3. Изображения и предобработка

Сеть ждёт тензор 3×224×224, нормированный средними и стандартными
отклонениями ImageNet. Для показа изображение нужно денормировать обратно.
Функция `to_display` переводит тензор в картинку 224×224×3 с диапазоном 0…1.
""")

code(r"""
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_tensor(path):
    image = Image.open(path).convert("RGB")
    return preprocess(image).unsqueeze(0), image


def to_display(tensor):
    image = tensor.detach().cpu()[0] * STD + MEAN
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def predict(tensor):
    with torch.no_grad():
        logits = model(tensor.to(DEVICE))
        probs = logits.softmax(dim=1)[0].cpu()
    return probs


dog_path = IMG_DIR / "dog.jpg"
dog_tensor, dog_image = load_tensor(dog_path)
probs = predict(dog_tensor)
top = torch.topk(probs, 5)

print("размер входа:", tuple(dog_tensor.shape))
for value, index in zip(top.values, top.indices):
    print(f"{categories[int(index)]:>25s}  {float(value):.4f}")

R["demo"] = {"clean_class": categories[int(top.indices[0])],
             "clean_prob": float(top.values[0])}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2),
                         gridspec_kw={"width_ratios": [1, 1.3]})
axes[0].imshow(dog_image)
axes[0].axis("off")
axes[0].set_title("Исходное изображение")

names = [categories[int(i)] for i in top.indices][::-1]
values = [float(v) for v in top.values][::-1]
axes[1].barh(names, values, color="#4c72b0")
axes[1].set_xlabel("вероятность")
axes[1].set_title("Пять самых вероятных классов")
for i, v in enumerate(values):
    axes[1].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "01_clean_prediction.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
Сеть уверенно узнаёт самоеда (66,7%), и в пятёрке лидеров только родственные
породы собак. Теперь добавим к пикселям небольшое возмущение.

## 4. Метод быстрого знака градиента

Идея FGSM проста. Функция потерь зависит от входа; её градиент показывает,
в какую сторону нужно изменить каждый пиксель, чтобы потеря выросла. При
обычном обучении мы меняем веса, чтобы потеря уменьшалась, — здесь мы меняем
вход, чтобы она росла, то есть чтобы сеть ошиблась сильнее.

Обновление делается по знаку градиента, а не по его величине: так каждый
пиксель сдвигается на одинаковую небольшую величину ε, и возмущение остаётся
равномерным и незаметным. Для ненаправленной атаки мы увеличиваем потерю
истинного класса:

$$x' = x + \varepsilon \cdot \mathrm{sign}\left(\nabla_x L(f(x), y_{true})\right)$$

Для направленной атаки уменьшаем потерю целевого класса, то есть идём против
градиента:

$$x' = x - \varepsilon \cdot \mathrm{sign}\left(\nabla_x L(f(x), y_{goal})\right)$$

Шагов может быть несколько: тогда на каждом шаге берётся возмущение ε / steps,
а суммарное отклонение остаётся в пределах ε. Такой вариант называют
итеративным FGSM (I-FGSM). После каждого шага тензор обрезается, чтобы
отклонение не превысило ε и чтобы значения остались в допустимом диапазоне
пикселей.
""")

code(r"""
def fgsm(model, x, y, eps, steps=1, targeted=False):
    # x — батч тензоров, y — батч целевых или истинных меток.
    adv = x.clone().detach()
    alpha = eps / steps
    for _ in range(steps):
        adv.requires_grad_(True)
        loss = F.cross_entropy(model(adv), y)
        grad = torch.autograd.grad(loss, adv)[0]
        if targeted:
            adv = adv - alpha * grad.sign()
        else:
            adv = adv + alpha * grad.sign()
        adv = adv.detach().clamp(x - eps, x + eps)
        adv = adv.clamp((0 - MEAN.to(adv.device)) / STD.to(adv.device),
                        (1 - MEAN.to(adv.device)) / STD.to(adv.device))
    return adv.detach()
""")

md(r"""
## 5. Направленная атака на изображение собаки

Целевой класс — `bath towel` (номер 434), как в методичке. Сначала возьмём
слабое возмущение ε = 0,01 и пять шагов, затем усилим атаку до ε = 0,05 и
десяти шагов.
""")

code(r"""
def describe(tensor):
    probs = predict(tensor)
    index = int(probs.argmax())
    return categories[index], float(probs[index]), probs


def attack_report(name, tensor, target_index, eps, steps):
    target = torch.full((tensor.shape[0],), target_index, dtype=torch.long,
                        device=DEVICE)
    start = time.time()
    adv = fgsm(model, tensor.to(DEVICE), target, eps=eps, steps=steps,
               targeted=True)
    elapsed = time.time() - start
    clean_name, clean_prob, _ = describe(tensor)
    adv_name, adv_prob, adv_probs = describe(adv)
    print(f"{name}: eps={eps}, steps={steps}")
    print(f"  было:        {clean_name} ({clean_prob:.3f})")
    print(f"  цель:        {categories[target_index]}")
    print(f"  стало:       {adv_name} ({adv_prob:.3f})")
    print(f"  время:       {elapsed:.1f} с")
    return adv, adv_probs


adv_weak, _ = attack_report("слабая атака", dog_tensor, GOAL, 0.01, 5)
adv_strong, probs_strong = attack_report("сильная атака", dog_tensor, GOAL, 0.05, 10)
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
axes[0].imshow(to_display(dog_tensor))
axes[0].set_title(f"исходное: {categories[int(probs.argmax())]}", fontsize=10)
axes[1].imshow(to_display(adv_strong))
axes[1].set_title(f"атака: {categories[int(probs_strong.argmax())]}", fontsize=10)
diff = to_display(adv_strong) - to_display(dog_tensor)
axes[2].imshow((diff - diff.min()) / (diff.max() - diff.min() + 1e-12))
axes[2].set_title("разница (усилена)", fontsize=10)
for ax in axes:
    ax.axis("off")
fig.suptitle("Направленная атака: цель — bath towel", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "02_attack_demo.png", dpi=140, bbox_inches="tight")
plt.show()

pixel_shift = float((to_display(adv_strong) - to_display(dog_tensor)).__abs__().max())
print("максимальное изменение пикселя в шкале 0…1:", round(pixel_shift, 4))
R["demo"]["strong"] = {
    "eps": 0.05, "steps": 10,
    "adv_class": categories[int(probs_strong.argmax())],
    "adv_prob": float(probs_strong.max()),
    "pixel_shift": pixel_shift,
}
""")

md(r"""
На картинке усиленная разница выглядит как цветной шум, но в исходном
масштабе это изменение меньше одной сотой диапазона яркости. Если напечатать
такое изображение или посмотреть на него на экране, отличий не видно.

## 6. Массовый эксперимент

Для статистики нужен набор изображений. Возьмём фотографии цветов из
локального набора Oxford Flowers 102: они не скачиваются из интернета, а
сеть всё равно даёт на них осмысленные классы ImageNet (ромашка, мак,
подсолнух и т.п.). Оставим 20 изображений, которые сеть распознаёт увереннее
всего, — на них атака показательнее.
""")

code(r"""
paths_all = sorted(FLOWERS.glob("jpg/*.jpg"))
rng = np.random.default_rng(SEED)
sample_paths = list(rng.choice(paths_all, size=60, replace=False))

images, clean_probs = [], []
for path in sample_paths:
    tensor, _ = load_tensor(path)
    images.append(tensor)
    clean_probs.append(predict(tensor))

clean_conf = torch.tensor([float(p.max()) for p in clean_probs])
order = torch.argsort(clean_conf, descending=True)[:20]
batch_paths = [sample_paths[int(i)] for i in order]
batch = torch.cat([images[int(i)] for i in order]).to(DEVICE)
clean_probs = torch.stack([clean_probs[int(i)] for i in order])
clean_pred = clean_probs.argmax(dim=1)

print("изображений в эксперименте:", len(batch_paths))
print("средняя уверенность на них:",
      round(float(clean_conf[order].mean()), 4))
print("классы:", [categories[int(i)] for i in clean_pred[:5]], "...")
R["batch"] = {
    "n": len(batch_paths),
    "mean_clean_confidence": float(clean_conf[order].mean()),
    "clean_classes": [categories[int(i)] for i in clean_pred],
}
""")

md(r"""
## 7. Влияние силы возмущения ε

Зафиксируем десять шагов для направленной атаки и один шаг для
ненаправленной и пройдём по значениям ε от 0,002 до 0,1. Атака считается
успешной, если предсказанный класс совпал с целевым (направленная) или просто
изменился (ненаправленная).
""")

code(r"""
EPSILONS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
target_batch = torch.full((len(batch),), GOAL, dtype=torch.long, device=DEVICE)

eps_stats = []
for eps in EPSILONS:
    start = time.time()
    adv_t = fgsm(model, batch, target_batch, eps=eps, steps=10, targeted=True)
    adv_u = fgsm(model, batch, clean_pred.to(DEVICE), eps=eps, steps=1,
                 targeted=False)
    with torch.no_grad():
        probs_t = model(adv_t).softmax(dim=1)
        probs_u = model(adv_u).softmax(dim=1)
    success_t = (probs_t.argmax(dim=1) == GOAL).float().mean().item()
    success_u = (probs_u.argmax(dim=1) != clean_pred.to(DEVICE)).float().mean().item()
    target_prob = probs_t[:, GOAL].mean().item()
    eps_stats.append({"eps": eps, "targeted": success_t,
                      "untargeted": success_u, "target_prob": target_prob,
                      "time": time.time() - start})
    print(f"eps={eps:<5} направленная {success_t:6.1%} | "
          f"ненаправленная {success_u:6.1%} | "
          f"средняя P(цели) {target_prob:.3f}")

R["eps_sweep"] = eps_stats
""")

code(r"""
eps_values = [row["eps"] for row in eps_stats]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
axes[0].plot(eps_values, [row["targeted"] for row in eps_stats], "o-",
             label="направленная (10 шагов)", color="#c44e52")
axes[0].plot(eps_values, [row["untargeted"] for row in eps_stats], "s-",
             label="ненаправленная (1 шаг)", color="#4c72b0")
axes[0].set_xscale("log")
axes[0].set_xlabel("ε")
axes[0].set_ylabel("доля успешных атак")
axes[0].set_ylim(-0.02, 1.02)
axes[0].set_title("Успех атаки")
axes[0].legend()

axes[1].plot(eps_values, [row["target_prob"] for row in eps_stats], "o-",
             color="#55a868")
axes[1].set_xscale("log")
axes[1].set_xlabel("ε")
axes[1].set_ylabel("средняя вероятность цели")
axes[1].set_title("Уверенность сети в целевом классе")
fig.tight_layout()
fig.savefig(FIG / "03_epsilon_sweep.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
## 8. Влияние числа шагов

Сила атаки зависит не только от ε, но и от того, сколько раз мы добавляем
возмущение. Сравним 1, 3, 5 и 10 шагов при ε = 0,01 и 0,02: суммарное
отклонение ограничено одним и тем же ε, меняется только точность подбора
направления.
""")

code(r"""
STEPS_LIST = [1, 3, 5, 10]
steps_stats = {}
for eps in (0.01, 0.02):
    rows = []
    for steps in STEPS_LIST:
        adv = fgsm(model, batch, target_batch, eps=eps, steps=steps,
                   targeted=True)
        with torch.no_grad():
            probs = model(adv).softmax(dim=1)
        success = (probs.argmax(dim=1) == GOAL).float().mean().item()
        rows.append({"steps": steps, "success": success,
                     "target_prob": probs[:, GOAL].mean().item()})
        print(f"eps={eps} steps={steps:<2} успех {success:6.1%} | "
              f"P(цели) {probs[:, GOAL].mean().item():.3f}")
    steps_stats[str(eps)] = rows

R["steps_sweep"] = steps_stats
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 4.5))
for eps, color in ((0.01, "#4c72b0"), (0.02, "#c44e52")):
    rows = steps_stats[str(eps)]
    ax.plot([r["steps"] for r in rows], [r["success"] for r in rows], "o-",
            label=f"ε = {eps}", color=color)
ax.set_xlabel("число шагов")
ax.set_ylabel("доля успешных атак")
ax.set_ylim(-0.02, 1.02)
ax.set_title("Направленная атака: влияние числа шагов")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "04_steps.png", dpi=130, bbox_inches="tight")
plt.show()
""")

md(r"""
## 9. Примеры удачных и неудачных атак

Покажем по три изображения, на которых направленная атака сработала и не
сработала. Для каждого — исходный кадр, атакованный кадр и усиленная разница.
""")

code(r"""
attack_eps = 0.02
adv_all = fgsm(model, batch, target_batch, eps=attack_eps, steps=10,
               targeted=True)
with torch.no_grad():
    probs_all = model(adv_all).softmax(dim=1)
adv_pred = probs_all.argmax(dim=1)
success_mask = (adv_pred == GOAL).cpu()
print("успешных атак:", int(success_mask.sum()), "из", len(batch))

success_idx = torch.where(success_mask)[0][:3].tolist()
failure_idx = torch.where(~success_mask)[0][:3].tolist()


def draw_examples(indices, title, filename, target_name):
    if not indices:
        print("нет примеров для", title)
        return
    fig, axes = plt.subplots(len(indices), 3, figsize=(11, 3.3 * len(indices)))
    if len(indices) == 1:
        axes = axes[None, :]
    for row, idx in enumerate(indices):
        clean = to_display(batch[idx].cpu().unsqueeze(0))
        attacked = to_display(adv_all[idx].cpu().unsqueeze(0))
        diff = attacked - clean
        axes[row, 0].imshow(clean)
        axes[row, 0].set_title(f"было: {categories[int(clean_pred[idx])]}",
                               fontsize=9)
        axes[row, 1].imshow(attacked)
        axes[row, 1].set_title(f"стало: {categories[int(adv_pred[idx])]}",
                               fontsize=9)
        axes[row, 2].imshow((diff - diff.min()) / (diff.max() - diff.min() + 1e-12))
        axes[row, 2].set_title("разница", fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=135, bbox_inches="tight")
    plt.show()


draw_examples(success_idx, f"Атака удалась: цель — {categories[GOAL]}",
              "05_success.png", categories[GOAL])
draw_examples(failure_idx, "Атака не удалась",
              "06_failure.png", categories[GOAL])

R["examples"] = {
    "success": [{"clean": categories[int(clean_pred[i])],
                 "adv": categories[int(adv_pred[i])],
                 "target_prob": float(probs_all[i, GOAL])} for i in success_idx],
    "failure": [{"clean": categories[int(clean_pred[i])],
                 "adv": categories[int(adv_pred[i])],
                 "target_prob": float(probs_all[i, GOAL])} for i in failure_idx],
    "attack_eps": attack_eps,
}
""")

md(r"""
## 10. Итоги

Соберём числа в `results.json`, чтобы отчёт и ноутбук ссылались на одни и те
же значения.
""")

code(r"""
R["figures"] = sorted(p.name for p in FIG.glob("*.png"))
R["notes"] = [
    "CleverHans не используется: FGSM реализован напрямую в PyTorch.",
    "torch.hub.load('pytorch/vision:v0.10.0') заменён на torchvision.models.vgg11(weights=...).",
    "Названия классов берутся из weights.meta['categories'].",
    "Для массового эксперимента взяты 20 локальных изображений Oxford Flowers 102.",
]
Path("results.json").write_text(json.dumps(R, ensure_ascii=False, indent=2),
                                encoding="utf-8")
print("results.json сохранён, рисунков:", len(R["figures"]))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, "practice11.ipynb")
print("practice11.ipynb создан, ячеек:", len(cells))
