# -*- coding: utf-8 -*-
"""
최적화 BPE 토크나이저 (과제 범위 밖의 추가 구현).

src/bpe.py의 BPETokenizer를 상속하고 train과 encode만 바꾼다.
특수 토큰, save, load, decode는 그대로 물려받으므로 vocabulary 파일 형식이 같다.

결과는 BPETokenizer와 같다.
- train: 같은 텍스트에서 같은 merges(병합 순서)를 만든다. 동률 규칙도 같다(빈도 우선, 동률이면 작은 ID).
- encode: 같은 텍스트를 같은 토큰 ID로 바꾼다.
같은지 여부는 tests/test_bpe_fast.py에서 확인한다.

달라지는 것은 속도뿐이다.
- train: 병합마다 전체 pair를 다시 세지 않고, 이중 연결 리스트로 바뀐 위치 주변 pair만 갱신한다.
         최빈 pair는 heap에서 꺼낸다 (오래된 항목은 버전으로 걸러내는 지연 삭제).
- encode: 병합 규칙마다 전체 리스트를 다시 만들지 않고, pair가 있는 위치만 찾아 병합한다.

사용:
    from src.bpe_fast import FastBPETokenizer
    tok = FastBPETokenizer(vocab_size=1000).train(text)   # 또는 .load(path)

    # tests·노트북처럼 src가 sys.path에 있을 때
    from bpe_fast import FastBPETokenizer
"""
import heapq

try:
    from .bpe import BYTE_OFFSET, NUM_BYTES, BPETokenizer
except ImportError:   # tests·노트북처럼 src를 sys.path에 넣고 `import bpe_fast`로 쓸 때
    from bpe import BYTE_OFFSET, NUM_BYTES, BPETokenizer


class FastBPETokenizer(BPETokenizer):
    """BPETokenizer와 같은 결과를 내는 최적화 버전."""

    def train(self, corpus: str):
        """
        증분 Pair 빈도 업데이트를 사용하는 최적화 BPE 학습.
        """

        self._init_special_tokens()

        token_ids = [b + BYTE_OFFSET for b in corpus.encode("utf-8")]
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
                if (token_ids[left], token_ids[right]) != best_pair:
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

    def encode(self, text: str, add_bos_eos: bool = False) -> list[int]:

        token_ids = [b + BYTE_OFFSET for b in text.encode("utf-8")]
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
