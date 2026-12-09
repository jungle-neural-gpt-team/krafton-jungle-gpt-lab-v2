# e8_backbone_*.pth 를 만든 조건

- 코드: commit 9f21e87 (tag: e8-pretrain-run)
- 실행: 2026-12-08 15:52~15:55
- 명령:
      python experiments/e8_report/e8_tune_finetune.py pretrain \
        --backbones light e7best \
        --max-steps 1500 --eval-every 25 --patience 6
- 데이터: Light 규모 (nsmc_lm_train.txt 앞 100,000자 = 82,106 토큰, vocab 1,000)
          val은 nsmc_lm_val.txt 앞 20,000자
- 결과: light  best val 4.8815 @ step 1475 (max_steps 도달)
        e7best best val 4.7365 @ step  475 (조기 종료, stopped 625)
- 체크포인트 sha256:
      e7best 3d3692411c5c58bb15e6c814eadf862bcd575682f4d57aa5e3a7d09cb7896e0e
      light  8f513803d84f8bfc7906396c67d42c567b707a649f4d9e2fc19ec97ca28d4ed0

주의: 현재 코드(b7f6ede 이후)로 재현하려면 --backbones light e7best --slow-bpe 를
명시해야 한다. 기본값에 e7wide가 추가됐고 토크나이저가 FastBPETokenizer로 바뀌었다.
