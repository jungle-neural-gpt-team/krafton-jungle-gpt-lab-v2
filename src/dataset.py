"""
GPT 사전 학습용 Dataset / DataLoader.  (교재 2.6)

[학생 구현] GPTDatasetV1.__init__의 슬라이딩 윈도 루프   (약 4줄)
[제공]     __len__, __getitem__, create_dataloader_v1
"""
import torch
from torch.utils.data import DataLoader, Dataset


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)

        # 마지막 입력 토큰의 정답까지 있는 시작점만 stride 간격으로 방문한다.
        for start in range(0, len(token_ids) - max_length, stride):
            end = start + max_length

            # 입력과 같은 길이로 자르되, 정답은 한 칸 뒤에서 시작한다.
            input_chunk = token_ids[start:end]
            target_chunk = token_ids[start + 1:end + 1]

            # 토큰 ID를 정수 텐서로 바꿔 같은 순서로 저장한다.
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, tokenizer, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers)
