## TODO 오늘의 질문
### 1. Input과 Target이 한 칸 차이인 이유는 무엇인가?
- Input x와 Target y는 동일한 시퀀스에서 한 칸씩 이동한 관계다.
- 각 입력 위치에서 다음에 등장할 토큰을 예측하도록 학습하기 위함이다.
### 2. Stride를 Max_length보다 작게 하면 샘플 수와 겹침이 어떻게 달라지는가?
- Stride가 작을수록 샘플 수가 증가하고 샘플 간 중복이 많아진다.
- Max_length가 4일 때 Stride가 1이면 3개, 3이면 1개가 중복된다.
- Stride가 Max_length와 같으면 중복이 발생하지 않는다.
- 중복이 많으면 문맥을 공유하는 학습 샘플을 확보할 수 있지만, 학습 데이터와 연산 비용도 증가한다. 데이터 크기와 문맥 유지, 연산 비용을 고려해 조정해야 한다.
### 3. Token Embedding과 Position Embedding은 각각 무엇을 표현하는가?
- Token Embedding은 토큰 ID를 학습 가능한 임베딩 행렬을 통해 벡터로 변환한 값이다.
- Position Embedding은 토큰이 입력 시퀀스에서 몇 번째 위치에 있는지 표현하는 벡터다.
- Relative Position Embedding은 토큰 간의 상대적인 거리와 순서를 표현한다.