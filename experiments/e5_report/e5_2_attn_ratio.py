# -*- coding: utf-8 -*-
"""e5_2: 같은 앞 문장 뒤에 '지금 토큰'만 바꿨을 때, 어텐션이 앞 토큰들에 주는 비율이 어떻게 달라지나.

숏컷 없는 모델(none)과 숏컷 있는 모델(res_ln)을 시드 0으로 학습(처음 한 번만, 이후 저장본 사용)하고,
앞 문장 + 지금 토큰을 넣어 마지막 위치의 어텐션 비율(헤드 16개 평균)을 표로 출력한다.

    python experiments/e5_report/e5_2_attn_ratio.py
    python experiments/e5_report/e5_2_attn_ratio.py --prefix "이 영화 진짜" --cands ㅋ 는 다 . 재밌
결과: e5_2_attn_ratio.md (표), e5_2_none_s0.pt / e5_2_res_ln_s0.pt (학습된 모델)
"""
import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e5_2_shortcut_gain as G  # noqa: E402

E = G.E


def get_model(arch, train_dl):
    ck = HERE / f"e5_2_{arch}_s0.pt"
    m = G.Net(arch)
    if ck.exists():
        m.load_state_dict(torch.load(ck))
    else:
        m = G.train(arch, 0, train_dl)
        torch.save(m.state_dict(), ck)
    return m.eval()


@torch.no_grad()
def ratios(m, ids):
    x = torch.tensor([ids])
    h0 = m.tok(x) + m.pos(torch.arange(len(ids)))
    _, w = m.mix(m.norm(h0), return_attention_weights=True)
    return w.mean(1)[0, -1].tolist()            # 마지막 위치가 각 위치에 준 비율


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="이 영화 진짜")
    ap.add_argument("--cands", nargs="+", default=["ㅋ", "는", "다", ".", "재밌"])
    a = ap.parse_args()
    E.set_scale("light")
    data, _ = E.load_data(25)
    tok = E.BPETokenizer().load(G.ROOT / E.LIGHT_DATA["vocab_path"])
    pre = tok.encode(a.prefix)
    names = [tok.decode([i]).replace(" ", "␣") for i in pre]
    lines = [f"# 지금 토큰만 바꿨을 때 어텐션 비율 (앞 문장: \"{a.prefix}\")", "",
             "마지막 위치(지금 토큰)가 앞 토큰들과 자기 자신에게 준 비율, 헤드 16개 평균, 시드 0.", ""]
    for arch, title in (("none", "숏컷 없음"), ("res_ln", "숏컷 있음")):
        m = get_model(arch, data[0])
        lines += [f"## {title}", "", "| 지금 토큰 | " + " | ".join(names) + " | 자기 자신 |",
                  "|:--|" + "--:|" * (len(names) + 1)]
        for c in a.cands:
            cid = tok.encode(c)[-1]
            r = ratios(m, pre + [cid])
            lines.append(f"| {tok.decode([cid]).replace(' ', '␣')} | " + " | ".join(f"{v:.2f}" for v in r) + " |")
        lines.append("")
    out = HERE / "e5_2_attn_ratio.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("저장:", out)


if __name__ == "__main__":
    main()
