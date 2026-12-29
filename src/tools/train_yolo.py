"""Treina o modelo YOLO (enemy, loot, gate) a partir do dataset anotado.

Pré-requisito:
    pip install ultralytics

Uso:
    python -m src.tools.train_yolo --data dataset/yolo/data.yaml --epochs 80
"""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina modelo YOLO leve para o Dungeon Rampage Bot.")
    parser.add_argument("--data", type=Path, required=True, help="Caminho para o arquivo data.yaml do dataset YOLO.")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Modelo base Ultralytics (padrão: yolo11n.pt).")
    parser.add_argument("--epochs", type=int, default=80, help="Número de épocas de treino (padrão: 80).")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamanho de entrada das imagens (padrão: 640).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (padrão: 16).")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Arquivo data.yaml não encontrado: {args.data}")

    from ultralytics import YOLO

    root = Path(__file__).resolve().parent.parent.parent
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(root / "dataset" / "runs"),
        name="dungeon_rampage",
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        target = models_dir / "best.pt"
        shutil.copy2(best_weights, target)
        print(f"Modelo final copiado para: {target}")


if __name__ == "__main__":
    main()
