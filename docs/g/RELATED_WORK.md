# 중첩 차량 탐지 문헌 검토

기존 [C 서지 검토](../c/RELATED_WORK.md) 및 [F의 증류 비교](../f/PLAN.md)를 확장했다. 다음은 직접 비교할 핵심 접근이며 논문을 전수 검색하거나 모두 재현한 결과는 아니다.

|문헌|간섭 처리와 G의 차이|
|---|---|
|[Repulsion Loss, Wang 등, CVPR 2018](https://arxiv.org/abs/1711.07752)|다른 GT와 다른 대상의 예측에 밀어내는 힘을 적용한다. G의 기준점은 자기 GT, 방향은 이웃과의 네 변 차이다.|
|[Occlusion-aware R-CNN, Zhang 등, ECCV 2018](https://openaccess.thecvf.com/content_ECCV_2018/papers/Shifeng_Zhang_Occlusion-aware_R-CNN_Detecting_ECCV_2018_paper.pdf)|보행자 부분 특징과 위치 일관성에 주목한다. KITTI에는 부분 가시성 마스크가 없어 그대로 해석하기 어렵다.|
|[Adaptive NMS, Liu 등, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Liu_Adaptive_NMS_Refining_Pedestrian_Detection_in_a_Crowd_CVPR_2019_paper.pdf)|혼잡도별 억제 기준을 바꾼다. G에서는 NMS를 고정해 학습 효과를 관찰한다.|
|[Detection in Crowded Scenes, Chu 등, CVPR 2020](https://arxiv.org/abs/2003.09163)|한 proposal에 여러 예측 및 set 단위 억제를 도입한다. G는 anchor별 출력 수를 바꾸지 않는다.|
|[Deformable DETR, Zhu 등](https://arxiv.org/abs/2010.04159), [EfficientDet, Tan 등](https://arxiv.org/abs/1911.09070)|참조점 주변 희소 attention 또는 가중 양방향 피라미드로 특징을 바꾼다. 회귀 손실과 동시에 적용하면 효과 분리가 어렵다.|
|[TOOD](https://openaccess.thecvf.com/content/ICCV2021/html/Feng_TOOD_Task-Aligned_One-Stage_Object_Detection_ICCV_2021_paper.html), [GFL](https://arxiv.org/abs/2006.04388), [GFLV2](https://arxiv.org/abs/2011.12885), [VarifocalNet](https://arxiv.org/abs/2008.13367)|할당, 위치 분포와 분류 점수 정합의 기존 연구다. G에서는 TAL과 DFL을 재사용한다.|
|[Localization Distillation](https://arxiv.org/abs/2102.12252), [FGD](https://arxiv.org/abs/2111.11837), [GID](https://openaccess.thecvf.com/content/CVPR2021/papers/Dai_General_Instance_Distillation_for_Object_Detection_CVPR_2021_paper.pdf)|위치 분포·특징·인스턴스 관계를 전달한다. G는 학습용 교사 없이 GT 이웃을 사용한다.|
|[Enhancing YOLO for occluded vehicle detection, Scientific Reports 2024](https://www.nature.com/articles/s41598-024-70695-x)|가림 차량에 attention과 CIoU-RepLoss를 이미 적용했다. YOLO에 repulsion을 추가한 것만으로는 차별화가 어렵다.|
|[DOMino-YOLO, Fu 등, Remote Sensing 18(1)](https://www.mdpi.com/2072-4292/18/1/66)|항공 차량에서 변형 합성곱, 가림 인지 repulsion 및 가시성 가중 감독을 연구했다. KITTI 도로 장면으로 결과를 전용할 수 없다.|
|[국내 KCI 수록 엣지 기반 교통법규 위반 탐지 연구](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART003204575)|YOLOv8 기반 교통 환경 응용 및 시간축 검증을 다뤘다. G의 단일 프레임 중첩 두 차량 검출과 직접 성능 비교는 하지 않는다.|

위 연구의 공개 코드가 있더라도 같은 데이터·할당·초기화로 직접 비교하지 않았으므로 상대 우월성을 주장하지 않는다.
