# -*- coding: utf-8 -*-
"""
GPT 사전 학습 유틸리티.  (교재 5장, 부록 D.3)

[학생 구현] calc_loss_batch   (2줄)
[제공]     text_to_token_ids, token_ids_to_text, calc_loss_loader, evaluate_model,
           generate_and_print_sample, train_model_simple, generate, plot_losses,
           save_checkpoint, load_checkpoint
"""
import matplotlib.pyplot as plt
import torch

try:
    from .model import generate_text_simple
except ImportError:
    from model import generate_text_simple


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    return torch.tensor(encoded).unsqueeze(0)  # batch 차원 추가


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    """
    한 배치의 next-token cross entropy loss를 계산한다.

    input_batch:  (B, T) 토큰 ID
    target_batch: (B, T) 각 위치에서 예측할 다음 토큰 클래스 인덱스 (0..V-1)
                  호출하는 쪽에서 이미 다음 토큰으로 만들어 둔 값이라고 가정한다.

    logits = model(input_batch)  # (B, T, V)

    F.cross_entropy는 (N, C) 점수와 (N,) 정답 인덱스를 기대한다.
    여기서 N = B*T (전체 예측 위치 수), C = V (위치당 후보 클래스 수)다.
    logits를 (B*T, V)로, target_batch를 (B*T,)로 같은 순서로 펼친다.

    loss = -1/N * Σ_i log p_i(y_i)
    y_i는 i번째 위치의 정답 클래스 ID, p_i(y_i)는 모델이 그 클래스에 준 확률이다.

    검증: 학습 전 loss는 대략 ln(V) 근처여야 한다.
         V=200이면 ln(200) ≈ 5.3.
         크게 다르면 V, target shape/dtype, logits-target 정렬,
         logits에 softmax를 또 넣었는지 확인한다.
    """
    input_batch = input_batch.to(device)   # (B, T)
    target_batch = target_batch.to(device) # (B, T)
    logits = model(input_batch)            # (B, T, V)
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), # (B*T, V)
        target_batch.reshape(-1)  # (B*T,)
    )

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded, max_new_tokens=50, context_size=context_size)
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    print(decoded_text.replace("\n", " "))
    model.train()


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer,
                       grad_clip=None, ckpt_path=None):
    """교재 5.2의 사전 학습 루프. 반환: (train_losses, val_losses, track_tokens_seen)

    grad_clip을 주면 부록 D.3의 gradient clipping을 적용하고,
    ckpt_path를 주면 epoch마다 교재 5.4 형식의 checkpoint를 저장합니다.
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()                                  # 이전 step의 gradient 초기화
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()                                        # gradient 계산
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()                                       # parameter 갱신
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)
        if ckpt_path:
            save_checkpoint(model, optimizer, ckpt_path)

    return train_losses, val_losses, track_tokens_seen

def generate(model, idx, max_new_tokens, context_size,
             temperature=0.0, top_k=None, eos_id=None):
    """
    idx: (B, T0) 현재 토큰 ID 열
    max_new_tokens: 새로 만들 토큰 수
    context_size: 모델이 볼 최대 문맥 길이
    temperature: 0이면 greedy, >0이면 샘플링
    top_k: >0이면 상위 k개만 후보로 남김
    eos_id: 배치 내 모든 시퀀스가 이 토큰이면 중단 (EOS는 추가하지 않음)
    return: (B, T_final)
    """
    for _ in range(max_new_tokens):
        # 현재 길이 T에서 뒤에서 context_size개만 자름
        idx_cond = idx[:, -context_size:]          # (B, L), L = min(T, context_size)
        L = idx_cond.size(1)
        with torch.no_grad():
            logits = model(idx_cond)               # (B, L, V)
        # 마지막 위치만 사용: t 위치의 logits는 t+1을 예측하므로
        # 현재 시퀀스 다음 토큰은 마지막 위치의 logits에서 뽑음
        logits = logits[:, -1, :]                  # (B, V)
        if top_k is not None:
            # 상위 k개 점수만 남김: (B, k)
            k = min(top_k, logits.size(-1))
            top_logits, _ = torch.topk(logits, k)   # (B, k)
            min_val = top_logits[:, -1:]            # (B, 1), top-k 중 최솟값
            # top-k 밖은 -inf로 만들어 확률 0으로 만듦: (B, V)
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf"), device=logits.device),
                logits,
            )
        if temperature > 0.0:
            # 로짓을 T로 나눔: (B, V) / scalar -> (B, V)
            logits = logits / temperature
            # 마지막 축 V에 대해 합이 1인 확률: (B, V)
            probs = torch.softmax(logits, dim=-1)
            # 확률에 비례해 토큰 하나 샘플: (B, 1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            # temperature=0이면 greedy: 가장 큰 점수 하나: (B, V) -> (B, 1)
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        # 배치 안의 모든 줄이 EOS를 냈으면 중단.
        # EOS는 idx에 추가하지 않음.
        if eos_id is not None and (idx_next == eos_id).all():
            break
        # (B, T) + (B, 1) -> (B, T+1)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx  # (B, T_final)

def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, path=None):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def save_checkpoint(model, optimizer, path):
    """교재 5.4 형식으로 model과 optimizer 상태를 함께 저장합니다."""
    torch.save({"model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict() if optimizer else None}, path)


def load_checkpoint(model, optimizer, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return model
