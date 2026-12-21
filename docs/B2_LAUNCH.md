# B2 실행 제어기

현재 단계에서는 로컬 CPU 점검만 수행한다. 기본 명령은 개발 키트 SHA-256을 검사한다. 제어기의 별도 단위 테스트는 네트워크를 모의 처리한다.

```bash
.venv/bin/python scripts/b2_launch.py
.venv/bin/python -m pytest -q tests/test_b2_launch.py
```

## 이후 유료 실행이 승인된 경우

기존 Pod를 사용자가 다시 시작한 뒤, experiment 브랜치의 작업 디렉터리에서 아래 명령 한 번으로 실행한다. 제어기에는 Pod를 시작하거나 삭제하는 기능이 없다.

```bash
caffeinate -i .venv/bin/python scripts/b2_launch.py --execute
```

- macOS 로컬 Python 3.12, curl, SSH, git 및 인증된 gh를 사용한다. 기존 outputs/pod.env에서 RESEARCH_POD와 RESEARCH_VOLUME만 읽는다. API 키는 로컬 ~/.config/runpod/api_key에만 유지한다. ~/.ssh/runpod_yolo를 사용하며 -F /dev/null로 SSH 설정을 우회한다. API에서 현재 접속 IP와 포트를 읽는다. accept-new는 처음 보는 호스트 키를 등록하며 알려진 키가 바뀌면 연결을 거부한다.
- 원격 GPU 시간은 Pod 시작부터 계산한다. 시간당 요금이 $5를 초과하거나 대상 리소스가 다르면 실행을 거부한다. 기존에 예약된 더 이른 시각, 시작 후 6시간, $36 도달 시각 중 가장 이른 시점으로 stopAt을 설정하고 재조회한다. 그보다 10분 앞선 시각을 작업 제한으로 전달한다. 저장소와 네트워크 비용, 요금 변경 및 API 장애는 보장 범위에서 제외한다. 서버 예약이 확인되기 전 오류가 발생하면 사용자 콘솔의 Pod 상태를 즉시 확인해야 한다.
- /workspace/ai-model-b2에 고정 커밋의 scripts, configs, src, tests와 outputs/review/devkit.zip을 전달한다. /workspace/ai-model의 기존 가상 환경, 원본 가중치, data의 원본 영상·라벨·메타데이터와 전처리 디렉터리를 링크한다. 이는 읽기 전용 용도이며 파일시스템 권한을 바꾸지 않는다. 해당 경로와 동일 CUDA 환경 및 C++17 컴파일러가 필요하다.
- 로컬 제어기는 출력 디렉터리 잠금으로 중복 실행을 차단한다. 원격 nohup 작업은 SSH가 끊겨도 계속된다. 연결 실패 후 재시도하며 로컬 세션이 끊기면 같은 명령으로 동일 커밋에 재접속한다. 원격 state와 logs를 확인한다. 임의 커밋 교체는 허용하지 않는다.
- 완료 시 outputs/b2-backup 아래에 원격 로그, 상태, 결과와 체크포인트를 보관한다. 로컬 및 원격 SHA-256을 검증하고 정해진 집계표와 그림만 docs/b2/results에 복사한다. 해당 파일만 #25로 커밋한 뒤 experiment에 일반 Push를 수행하고 원격 해시와 이슈 댓글을 확인한다. 사용자 검토용 이슈는 열린 채로 둔다.
- 모든 작업이 성공하면 Pod ID, 볼륨과 시작 시각을 재확인한 뒤 Stop을 요청하고 상태를 재조회한다. 백업 또는 GitHub 반영 실패 시 예약 종료는 유지된다. 로컬 컴퓨터가 꺼져 있으면 백업과 GitHub 동기화가 진행되지 않는다. 전체 유료 경로는 아직 실측하지 않았다.
