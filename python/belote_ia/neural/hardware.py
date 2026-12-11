"""Composants du PC (processeur, carte graphique) et vitesse de calcul attendue.

Sert à estimer la durée des entraînements **avant** toute mesure sur ce PC. Après une
calibration (calibrate.py) ou une première tâche, les vitesses mesurées prennent le relais.

Un point important pour les processeurs Intel récents (12e génération et après) : ils ont deux
sortes de cœurs.
- Les **cœurs P** (« performance ») : rapides.
- Les **cœurs E** (« efficacité ») : environ deux fois plus lents, mais nombreux.
Les cœurs P savent en plus faire tourner deux **fils d'exécution** chacun (hyperthreading),
mais le second fil n'apporte qu'environ 20 % de plus. Windows annonce donc plus de « cœurs »
(en fait de fils) qu'il n'y a de vraie puissance : un i5-13450HX annonce 16 fils pour
6 cœurs P + 4 cœurs E. Lancer 15 processus ne va donc pas 15 fois plus vite qu'un seul.
"""

from __future__ import annotations

import os
import platform
import re

#: Puissance relative d'un cœur E par rapport à un cœur P, et gain du second fil d'un cœur P.
E_CORE = 0.55
SMT_BONUS = 0.2
#: Quand tous les cœurs travaillent, un portable baisse sa fréquence (chaleur, consommation).
ALL_CORE_FACTOR = 0.9

#: Processeurs connus : (cœurs P, cœurs E, vitesse d'un cœur P par rapport au serveur de
#: référence où les vitesses par défaut ont été mesurées). Valeurs approximatives.
KNOWN_CPUS = {
    "i5-12450HX": (4, 4, 1.15),
    "i5-12500H": (4, 8, 1.15),
    "i5-13420H": (4, 4, 1.2),
    "i5-13450HX": (6, 4, 1.3),
    "i5-13500HX": (6, 8, 1.3),
    "i7-12650H": (6, 4, 1.25),
    "i7-13620H": (6, 4, 1.3),
    "i7-13650HX": (6, 8, 1.4),
    "i7-13700HX": (8, 8, 1.4),
    "i7-14650HX": (8, 8, 1.45),
    "i7-14700HX": (8, 12, 1.5),
    "i9-13900HX": (8, 16, 1.55),
    "i9-14900HX": (8, 16, 1.6),
}

#: Cartes graphiques : temps pour une décision et une époque d'imitation (secondes). Le réseau
#: est petit : c'est surtout le va-et-vient entre processeur et carte qui compte.
KNOWN_GPUS = {
    "5050": 4.5e-6,
    "5060": 4e-6,
    "5070": 3.5e-6,
    "5080": 3e-6,
    "5090": 3e-6,
    "4050": 5e-6,
    "4060": 4.5e-6,
    "4070": 4e-6,
}
DEFAULT_GPU = 5e-6

_cpu_cache: dict | None = None


def cpu_name() -> str:
    """Nom commercial du processeur (« 13th Gen Intel(R) Core(TM) i5-13450HX »)."""
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "processeur inconnu"


def cpu_info() -> dict:
    """Processeur : nom, fils, cœurs P / E (si connu) et vitesse relative."""
    global _cpu_cache
    if _cpu_cache is None:
        name = cpu_name()
        threads = os.cpu_count() or 2
        model = next((m for m in KNOWN_CPUS if re.search(rf"\b{re.escape(m)}\b", name, re.I)), None)
        if model:
            p, e, speed = KNOWN_CPUS[model]
            threads = max(threads, 2 * p + e)
            info = {"name": name, "model": model, "threads": threads, "p_cores": p, "e_cores": e,
                    "speed": speed, "known": True}
        else:
            # Inconnu : on suppose deux fils par cœur (au-delà de 4 fils) et des cœurs « moyens ».
            p = threads // 2 if threads >= 4 else threads
            info = {"name": name, "model": None, "threads": threads, "p_cores": p, "e_cores": 0,
                    "speed": 1.0, "known": False}
        _cpu_cache = info
    return _cpu_cache


def capacity(workers: int, cpu: dict | None = None) -> float:
    """Puissance de `workers` processus lancés en même temps, en « cœurs P » équivalents.

    Les processus occupent d'abord les cœurs P, puis les cœurs E, puis les seconds fils des
    cœurs P. Au-delà du nombre de fils, ajouter des processus n'apporte plus rien."""
    cpu = cpu or cpu_info()
    p, e, threads = cpu["p_cores"], cpu["e_cores"], cpu["threads"]
    w = max(1, min(int(workers), threads))
    cap = min(w, p) * 1.0
    w -= min(w, p)
    cap += min(w, e) * E_CORE
    w -= min(w, e)
    cap += min(w, threads - p - e) * SMT_BONUS
    if workers > p:
        cap *= ALL_CORE_FACTOR
    return cap


def gpu_train_speed(gpu_name: str | None) -> float:
    """Secondes par décision et par époque d'imitation sur cette carte graphique."""
    if not gpu_name:
        return DEFAULT_GPU
    for key, v in KNOWN_GPUS.items():
        if key in gpu_name:
            return v
    return DEFAULT_GPU


def describe(cpu: dict | None = None) -> str:
    cpu = cpu or cpu_info()
    short = re.sub(r"\(R\)|\(TM\)|CPU|@.*|\d+th Gen", "", cpu["name"]).strip()
    short = re.sub(r"\s+", " ", short)
    if cpu["known"]:
        return f"{short} ({cpu['p_cores']} cœurs P + {cpu['e_cores']} cœurs E, {cpu['threads']} fils)"
    return f"{short} ({cpu['threads']} fils)"
