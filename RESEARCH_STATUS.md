# KITTI 연구 진행 기록

2026-12-21 03:27 KST 기준 experiment 브랜치, 기존 HEAD 78c069c. #18 학습, #19 진단, #20 통계. 기존 #7 #10 #12–17 참조.

- RTX 4090 확인. /workspace 네트워크 마운트 확인, 볼륨 이름은 미확인. /workspace/ai-model 아래 setup.log 및 data 전송 중. 로컬 전송 세션 44120, 설치 PID 704. 최초 tar 소유권 복원 실패 후 --no-same-owner 적용.
- Experiment A 원시 결과 검산 중. B 체크포인트 없음. 다음 단계는 manifest 대조, smoke, calibration, full, 동일 GPU 평가와 진단, 통계, 보고서 및 백업.
- PID 1 경과 약 0.54시간, 시간당 $0.90 가정 약 $0.49. 청구서 미확인. runpodctl API 키 없음. 연산 제한과 별개로 Pod 중지 필요.
- 원격 작업 폴더에서 bash scripts/research.sh 로 재개. state 및 logs 확인 후 재개하며 기존 deadline 유지. 최종 결과는 experiments 하위에 저장.

## 2026-12-21 03:41 KST

- #18–20, HEAD aa99c64 원격 확인. A 재검산 통과, 8 tests passed. A 재현율 0.7355, L2 0.4158. 동일 GPU A 재평가 별도 저장 예정.
- CUDA 12.1 ultralytics 8.4.236 설치 성공. 원격 driver PID 986, state/current transfer. 입력 manifest 14966행. 전송 완료 후 state/upload.ok 생성. 학습 전 체크포인트 없음.
- API v1 DNS 오류 후 v2 단일 Pod 조회로 SSH와 볼륨 매칭. GPU 시작 12/21 02:54:59 KST, $0.89/h, 약 $0.69 사용. logs/usage.log는 보수적으로 $0.90/h 적용. 서버 stopAt 12/22 22:14:59 KST 확인. 중지 테스트 없음. 40시간 작업 제한 및 직전 epoch 저장.
