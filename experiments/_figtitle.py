# -*- coding: utf-8 -*-
"""그림 왼쪽 위에 '실험 번호. 질문?'과 '→ 결론(숫자)'을 적는다."""


def head(fig, question, answer, top=None):
    h = fig.get_size_inches()[1]
    fig.text(0.008, 1 - 0.08 / h, question, ha="left", va="top", fontsize=12.5, weight="bold", color="#212529")
    fig.text(0.008, 1 - 0.40 / h, "→ " + answer, ha="left", va="top", fontsize=10.5, color="#343a40")
    fig._head_top = 1 - 0.75 / h if top is None else top


def layout(fig):
    fig.tight_layout(rect=(0, 0, 1, getattr(fig, "_head_top", 1.0)))
