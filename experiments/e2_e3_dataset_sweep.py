import csv
from pathlib import Path
from src.dataset import create_dataloader_v1

def run_dataset_sweep(txt, tokenizer):
    max_lengths = [32, 64, 128, 256]
    stride_ratios = [0.25, 0.50, 0.75, 1.00]
    results = []
    for max_length in max_lengths:
        for ratio in stride_ratios:
            stride = max(1, int(max_length * ratio))
            dataloader = create_dataloader_v1(
                txt,
                tokenizer,
                batch_size=32,
                max_length=max_length,
                stride=stride,
                shuffle=False,
                drop_last=False,
            )
            sample_count = len(dataloader.dataset)
            result = {
                "max_length": max_length,
                "stride": stride,
                "stride_ratio": ratio,
                "overlap_tokens": max_length - stride,
                "overlap_ratio": 1 - ratio,
                "sample_count": sample_count,
                "batch_count": len(dataloader),
            }
            results.append(result)
            print(
                f"max_length={max_length:3d}, "
                f"stride={stride:3d}, "
                f"samples={sample_count:6d}"
            )
    # CSV 저장
    report_dir = Path(__file__).resolve().parent / "e2_report"
    report_dir.mkdir(parents=True, exist_ok=True)

    csv_path = report_dir / "e2_e3_dataset_results.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys(),
        )
        writer.writeheader()
        writer.writerows(results)

if __name__ == "__main__":
    from pathlib import Path
    from src.bpe_fast import FastBPETokenizer  # 결과는 src/bpe.py와 같고 인코딩만 빠름
    root = Path(__file__).resolve().parents[1]
    # 학습 텍스트 경로
    txt_path = root / "data" / "nsmc_lm_train.txt"
    txt = txt_path.read_text(encoding="utf-8")
    # 토크나이저 불러오기
    tokenizer_path = root / "experiments" / "e1_report" / "tokenizer.json"
    tokenizer = FastBPETokenizer()
    tokenizer.load(tokenizer_path)
    run_dataset_sweep(txt, tokenizer)