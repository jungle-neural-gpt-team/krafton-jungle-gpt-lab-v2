# -*- coding: utf-8 -*-
"""
UTF-8 byte-level BPE 토크나이저.

[학생 구현] get_pair_counts, merge_pair, BPETokenizer.train의 병합 루프  (합쳐서 약 17줄)
[제공]     그 외 전부 (특수 토큰, encode, decode, save, load)

get_pair_counts와 merge_pair는 torch도 UTF-8도 클래스 상태도 다루지 않는 순수 함수입니다.
train은 이 두 함수로 "가장 자주 붙어 나오는 pair를 새 token으로 등록"하는 과정을 반복합니다.
손으로 검산할 수 있으니, 막히면 tests/test_bpe.py의 예시를 종이에 써 보세요.
"""
import heapq
import time
import json
from pathlib import Path
from collections import Counter
PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]
SPECIAL_IDS = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
BYTE_OFFSET = len(SPECIAL_TOKENS)
NUM_BYTES = 256


def get_pair_counts(ids: list[int]) -> dict[tuple[int, int], int]:
    """
    TODO 1 (약 3줄): 인접한 token pair가 몇 번 나오는지 셉니다.

    예시:
        get_pair_counts([1, 2, 1, 2, 3]) -> {(1, 2): 2, (2, 1): 1, (2, 3): 1}
        get_pair_counts([])              -> {}

    힌트: zip(ids, ids[1:])를 쓰면 인접 쌍을 순회할 수 있습니다.
    """
    # 인접한 토큰 쌍을 zip으로 묶어서 Counter로 각 쌍의 등장 횟수를 셉니다. 
    pair_counts = Counter(zip(ids, ids[1:]))
    # 토큰 쌍을 Key로, 등장 횟수를 value로 반환한다. 
    return dict(pair_counts)      


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """
    TODO 2 (약 7줄): ids에서 pair가 나타나는 모든 자리를 new_id 하나로 바꿉니다.

    예시:
        merge_pair([1, 2, 1, 2, 3], (1, 2), 99) -> [99, 99, 3]
        merge_pair([5, 5, 5],       (5, 5), 99) -> [99, 5]   # 겹쳐서 쓰지 않음
        merge_pair([1, 2, 3],       (7, 8), 99) -> [1, 2, 3]

    주의:
    - 왼쪽부터 훑으면서 매칭되면 두 칸을 건너뜁니다. 겹쳐서 치환하면 안 됩니다.
    - 입력 리스트를 제자리에서 수정하지 말고 새 리스트를 반환하세요.
    """
    # 병합대상 토큰 쌍을 담을 리스트를 초기화합니다.
    merged_ids = []
    # 탐색을 시작할 인덱스 위치 
    i = 0
    while i < len(ids):
        # 탐색할 토큰이 남아있고, 현재 토큰과 다음 토큰이 병합 대상 pair와 일치하는지 확인합니다.
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            # 병합 대상 토큰 쌍이 발견되면, 새 토큰 ID를 추가합니다.
            merged_ids.append(new_id)
            i += 2  # Skip the next token since we merged this pair
        else:
            # 병합 대상이 아니면 현재 토큰 Id를 그대로 추가합니다.
            merged_ids.append(ids[i])
            i += 1
    return merged_ids


class BPETokenizer:
    def __init__(self, vocab_size: int = 3000):
        self.vocab_size = vocab_size
        self.id_to_token: dict[int, bytes] = {}
        self.token_to_id: dict[bytes, int] = {}
        self.merges: list[tuple[int, int]] = []
        self._init_special_tokens()

    def _init_special_tokens(self):
        self.id_to_token, self.token_to_id, self.merges = {}, {}, []
        for tok, idx in SPECIAL_IDS.items():
            b = tok.encode("utf-8")
            self.id_to_token[idx] = b
            self.token_to_id[b] = idx
        for v in range(NUM_BYTES):
            idx = BYTE_OFFSET + v
            b = bytes([v])
            self.id_to_token[idx] = b
            self.token_to_id[b] = idx

    def get_pad_id(self): return SPECIAL_IDS[PAD_TOKEN]
    def get_unk_id(self): return SPECIAL_IDS[UNK_TOKEN]
    def get_bos_id(self): return SPECIAL_IDS[BOS_TOKEN]
    def get_eos_id(self): return SPECIAL_IDS[EOS_TOKEN]
    def __len__(self): return len(self.id_to_token)

    def train(self, corpus: str):
        """
        TODO 3 (약 7줄): while 본문에서 merge 하나를 학습합니다.

        반복할 때마다:
          1) ids의 인접 pair 빈도를 셉니다. pair가 없으면 중단합니다.
          2) 가장 자주 나온 pair를 고릅니다. 빈도가 같으면 ID가 작은 pair를 고릅니다.
                 key=lambda p: (counts[p], -p[0], -p[1])
             이 규칙을 지켜야 제공된 data/*.json vocabulary와 같은 결과가 나옵니다.
          3) 가장 높은 빈도가 2 미만이면 중단합니다.
          4) 새 token을 등록합니다.
             - 새 ID는 현재 vocabulary 크기입니다. 260, 261, ... 순서로 늘어납니다.
             - 새 token의 bytes는 두 token의 bytes를 이어 붙인 값입니다.
             - id_to_token, token_to_id, merges 세 곳을 모두 갱신합니다.
          5) ids에서 그 pair를 새 ID로 병합합니다.

        encode는 merges를 학습 순서대로 다시 적용하며, k번째 merge의 ID를 260 + k로 계산합니다.
        따라서 merges의 순서와 새 ID 규칙이 어긋나면 encode 결과가 달라집니다.
        """
        
        self._init_special_tokens()

        # UTF-8 바이트를 초기 토큰 ID로 변환
        token_ids = [
            b + BYTE_OFFSET
            for b in corpus.encode("utf-8")
        ]
        n = len(token_ids)
        # 이중 연결 리스트
        prev_idx = [i - 1 for i in range(n)]
        next_idx = [i + 1 for i in range(n)]
        alive = [True] * n
        if n > 0:
            next_idx[-1] = -1
        # Pair별 등장 위치 관리
        pair_positions: dict[tuple[int, int], set[int]] = {}
        # Heap: (-빈도, 왼쪽 ID, 오른쪽 ID, 버전)
        heap = []
        # Pair별 현재 버전
        pair_versions: dict[tuple[int, int], int] = {}
        def refresh_heap(pair: tuple[int, int]):
            """Pair의 현재 빈도를 새로운 Heap 항목으로 등록한다."""
            version = pair_versions.get(pair, 0) + 1
            pair_versions[pair] = version
            positions = pair_positions.get(pair)
            if positions:
                heapq.heappush(
                    heap,
                    (
                        -len(positions),
                        pair[0],
                        pair[1],
                        version,
                    ),
                )

        def add_pair(left: int):
            """left 노드와 다음 노드 사이의 Pair를 등록한다."""
            if left == -1 or not alive[left]:
                return
            right = next_idx[left]
            if right == -1 or not alive[right]:
                return
            pair = (token_ids[left], token_ids[right])
            if pair not in pair_positions:
                pair_positions[pair] = set()
            positions = pair_positions[pair]
            if left not in positions:
                positions.add(left)
                refresh_heap(pair)

        def remove_pair(left: int):
            """left 노드에서 시작하는 Pair를 제거한다."""
            if left == -1 or not alive[left]:
                return
            right = next_idx[left]
            if right == -1:
                return
            pair = (token_ids[left], token_ids[right])
            positions = pair_positions.get(pair)
            if positions is None or left not in positions:
                return
            positions.remove(left)
            if not positions:
                del pair_positions[pair]
            # 빈도가 변경되었으므로 새 버전 등록
            refresh_heap(pair)

        def get_best_pair():
            """오래된 Heap 항목을 제거하고 현재 최빈 Pair를 반환한다."""
            while heap:
                neg_count, left_id, right_id, version = heapq.heappop(heap)
                pair = (left_id, right_id)
                positions = pair_positions.get(pair)
                # 삭제된 Pair인지 확인
                if positions is None:
                    continue
                # 이전 버전인지 확인
                if version != pair_versions.get(pair):
                    continue
                # 현재 빈도와 Heap에 기록된 빈도가 일치하는지 확인
                if -neg_count != len(positions):
                    continue
                return pair
            return None

        # 최초 한 번만 전체 Pair 빈도 계산
        for i in range(n - 1):
            add_pair(i)
        while len(self.id_to_token) < self.vocab_size:
            best_pair = get_best_pair()
            if best_pair is None:
                break
            # 등장 횟수가 2 미만이면 중단
            if len(pair_positions[best_pair]) < 2:
                break
            # 왼쪽부터 처리하기 위해 위치 정렬
            occurrences = sorted(pair_positions[best_pair])
            new_id = len(self.id_to_token)
            new_token = (
                self.id_to_token[best_pair[0]]
                + self.id_to_token[best_pair[1]]
            )
            # Vocabulary와 병합 규칙 등록
            self.id_to_token[new_id] = new_token
            self.token_to_id[new_token] = new_id
            self.merges.append(best_pair)
            # 선택된 Pair 병합
            for left in occurrences:
                if not alive[left]:
                    continue
                right = next_idx[left]
                if right == -1 or not alive[right]:
                    continue
                # 현재 Pair가 선택된 Pair인지 확인
                if (
                    token_ids[left],
                    token_ids[right],
                ) != best_pair:
                    continue
                before = prev_idx[left]
                after = next_idx[right]
                # 기존 인접 Pair 제거
                remove_pair(before)
                remove_pair(left)
                remove_pair(right)
                # 오른쪽 노드를 제거하고 왼쪽 노드에 새 토큰 기록
                token_ids[left] = new_id
                alive[right] = False
                next_idx[left] = after
                if after != -1:
                    prev_idx[after] = left
                # 변경된 위치 주변 Pair만 등록
                add_pair(before)
                add_pair(left)
            # 오래된 Heap 항목이 너무 많아지면 재구성
            if len(heap) > max(1000, len(pair_positions) * 4):
                heap.clear()
                for pair, positions in pair_positions.items():
                    version = pair_versions.get(pair, 0) + 1
                    pair_versions[pair] = version
                    heap.append(
                        (
                            -len(positions),
                            pair[0],
                            pair[1],
                            version,
                        )
                    )
                heapq.heapify(heap)
        return self


    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab_size": self.vocab_size,
                   "id_to_token": {str(k): list(v) for k, v in self.id_to_token.items()},
                   "merges": [list(p) for p in self.merges]}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.vocab_size = payload["vocab_size"]
        self.id_to_token = {int(k): bytes(v) for k, v in payload["id_to_token"].items()}
        self.token_to_id = {v: k for k, v in self.id_to_token.items()}
        self.merges = [tuple(p) for p in payload["merges"]]
        return self

    def encode(self, text: str, add_bos_eos: bool = False) -> list[int]:
        ids = [b + BYTE_OFFSET for b in text.encode("utf-8")]
        for rank, pair in enumerate(self.merges):
            ids = merge_pair(ids, pair, BYTE_OFFSET + NUM_BYTES + rank)
        if add_bos_eos:
            ids = [self.get_bos_id()] + ids + [self.get_eos_id()]
        return ids
    
    def encode_optimized(
        self,
        text: str,
        add_bos_eos: bool = False
    ) -> list[int]:
        token_ids = [
            b + BYTE_OFFSET
            for b in text.encode("utf-8")
        ]
        n = len(token_ids)
        if n == 0:
            ids = []
            if add_bos_eos:
                ids = [self.get_bos_id(), self.get_eos_id()]
            return ids

        # 이중 연결 리스트
        prev_idx = [i - 1 for i in range(n)]
        next_idx = [i + 1 for i in range(n)]
        next_idx[-1] = -1
        alive = [True] * n
        # Pair별 등장 위치
        pair_positions: dict[tuple[int, int], set[int]] = {}
        def add_pair(left: int):
            if left == -1 or not alive[left]:
                return
            right = next_idx[left]
            if right == -1:
                return
            pair = (token_ids[left], token_ids[right])
            pair_positions.setdefault(pair, set()).add(left)

        def remove_pair(left: int):
            if left == -1 or not alive[left]:
                return
            right = next_idx[left]
            if right == -1:
                return
            pair = (token_ids[left], token_ids[right])
            positions = pair_positions.get(pair)
            if positions is None:
                return
            positions.discard(left)
            if not positions:
                del pair_positions[pair]
        # 최초 Pair 위치 등록
        for i in range(n - 1):
            add_pair(i)
        # 학습된 병합 순서대로 적용
        for rank, pair in enumerate(self.merges):
            positions = pair_positions.get(pair)
            if not positions:
                continue
            # 기존 merge_pair와 동일하게 왼쪽부터 처리
            occurrences = sorted(positions)
            new_id = BYTE_OFFSET + NUM_BYTES + rank
            for left in occurrences:
                if not alive[left]:
                    continue
                right = next_idx[left]
                if right == -1:
                    continue
                if (token_ids[left], token_ids[right]) != pair:
                    continue
                before = prev_idx[left]
                after = next_idx[right]
                # 기존 Pair 제거
                remove_pair(before)
                remove_pair(left)
                remove_pair(right)
                # 두 노드를 하나로 병합
                token_ids[left] = new_id
                alive[right] = False
                next_idx[left] = after
                if after != -1:
                    prev_idx[after] = left
                # 변경된 위치 주변 Pair 등록
                add_pair(before)
                add_pair(left)
        # 최종 토큰 ID 생성
        ids = []
        current = 0
        while current != -1:
            ids.append(token_ids[current])
            current = next_idx[current]
        if add_bos_eos:
            ids = [self.get_bos_id()] + ids + [self.get_eos_id()]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = bytearray()
        for i in ids:
            if skip_special and i in (0, 1, 2, 3):
                continue
            out += self.id_to_token.get(i, b"")
        return out.decode("utf-8", errors="replace")
