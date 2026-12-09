# 미세 튜닝 실험 진행 상황 보기
#   python experiments/5_finetuning/status.py          # 한 번 보기
#   python experiments/5_finetuning/status.py watch    # 30초마다 새로 고침 (Ctrl+C로 끝)
import os, sys, re, json, time, glob
RES = os.environ.get("FINETUNE_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))


def show():
    rows = []
    for log in sorted(glob.glob(os.path.join(RES, "*.log"))):
        name = os.path.basename(log)[:-4]
        lines = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()
        js = os.path.join(RES, name + ".json")
        total = re.search(r"1 epoch (\d+) step", lines[0]) if lines else None
        last = next((l for l in reversed(lines) if l.strip().startswith("epoch")), "")
        m = re.search(r"epoch\s+([\d.]+).*val loss ([\d.]+) acc ([\d.]+) \| (\d+)s", last)
        if os.path.exists(js):
            r = json.load(open(js, encoding="utf-8"))
            state = f"끝   test 정확도 {r['test_acc'] * 100:5.1f}%  ({r['train_time'] / 60:.0f}분)"
        elif time.time() - os.path.getmtime(log) > 600:
            state = "멈춤 (10분 넘게 기록 없음, 다시 돌릴 예정)"
        elif m:
            state = f"진행 epoch {float(m.group(1)):4.2f}  val 정확도 {float(m.group(3)) * 100:5.1f}%  ({int(m.group(4)) / 60:.0f}분 경과)"
        else:
            state = "시작 중"
        rows.append(f"  {name:32s} {state}")
    print(time.strftime("%H:%M:%S"), f"| 실행 {len(rows)}개")
    print("\n".join(rows) if rows else "  아직 없음")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "watch":
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            show()
            time.sleep(30)
    else:
        show()
