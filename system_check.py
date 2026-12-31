import os
import platform
import shutil

import psutil
import torch

from russian_ai.config import make_config
from russian_ai.model import RussianTransformer, count_parameters


def gib(value):
    return value / (1024 ** 3)


def main():
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(os.getcwd())
    cpu_count = os.cpu_count() or 1

    print("=== RussianAI: аппаратная диагностика ===")
    print(f"OS: {platform.platform()}")
    print(f"CPU: {platform.processor() or 'не определён'} ({cpu_count} логических потоков)")
    print(f"RAM: {gib(memory.total):.1f} GiB всего; {gib(memory.available):.1f} GiB доступно")
    print(f"Диск: {gib(disk.free):.1f} GiB свободно из {gib(disk.total):.1f} GiB")

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA доступна: {torch.cuda.is_available()}")
    gpu_memory_gib = 0.0
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            total = getattr(props, "total_memory", 0)
            gpu_memory_gib = max(gpu_memory_gib, gib(total))
            print(f"GPU {index}: {props.name}; VRAM {gib(total):.1f} GiB")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("GPU: Apple Metal (MPS) доступен; объём unified memory см. в RAM выше.")
    else:
        print("GPU: CUDA/MPS не обнаружена; будет использован CPU.")

    vocab_size = 16000
    for profile in ("tiny", "base"):
        config = make_config(profile, vocab_size)
        model = RussianTransformer(config)
        print(f"Профиль {profile}: {count_parameters(model):,} параметров")

    if torch.cuda.is_available() and gpu_memory_gib >= 8 and memory.available >= 10 * 1024**3 and disk.free >= 30 * 1024**3:
        recommendation = "base можно оценивать коротким benchmark; перед долгим запуском измерь скорость."
    else:
        recommendation = "начни с tiny smoke-test; base оцени отдельным benchmark, не запускай длительное обучение вслепую."
    print(f"Рекомендация: {recommendation}")
    print("Диагностика ничего не загружает, не обучает и не расходует платные ресурсы.")


if __name__ == "__main__":
    main()
