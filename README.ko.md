# TLS 사전 지도 기반 보행 로봇 센서별 Ground Truth 취득 (PALoc 기반)

**다층 실내 복도에서 Boston Dynamics Spot(LiDAR / IMU / 카메라 / 레이더)의 지도 기준 궤적을 얻는 작업: PALoc front-end 를 FAST-LIVO2 로 교체하고 back-end 에 가드 세 개를 넣은 뒤, 궤적 GT 에 기대지 않는 방법으로 검증했다.**

[English README](README.md)

UROP(학부생 연구참여 프로그램) · 서울대 RPM Lab · 2026.06–12
지도교수: 김아영 교수님 · 담당 조교: 양우성

<p align="center">
  <img src="docs/figs/hero.png" width="900" alt="시스템 개요: TLS 사전 지도 + FAST-LIVO2 odometry → PALoc factor graph, 보라색이 이번 작업에서 바꾼 부분"/>
</p>

> **숫자보다 먼저 알아야 할 조건**
> - **센서 모드**: 2025 GaRLILEO 시퀀스(CorriLoop, BiCorridor)는 bag 에 카메라가 없어 FAST-LIVO2 를 **LIO 모드**로 돌렸다. 2026 시퀀스(12F, 1213)는 **카메라 ON**(노출 추정 OFF, outlier 한도 100)이다.
> - **2025 GT 는 순환적이다**: 데이터셋 저자가 PALoc + FAST-LIO2 로 만든 GT 라 같은 계열의 방법이다. GT 대비 APE 는 참고값이지 우리 오차의 상한이 아니다.
> - **2026 은 GT 가 없다**: 12F·1213 은 TLS 지도와 레이더 도플러 속도로만 검증했다.
> - **반복 횟수**: 2025 시퀀스는 조건당 5런, 2026 시퀀스는 조건당 1런.
> - **시퀀스별 우회책**: 12F 초기 자세 수평화, 1213 루프 ICP 점수 한도 0.15.
> - **검증 안 된 것**: 2026 의 절대 정확도, 라이브(실시간) 실행, 실외.
> - **정정**: 9월에 "1213 첫 복도에서 odometry 가 약 10 % 더 간다"고 했던 것은 틀렸다. PALoc 시작 위치가 복도 방향으로 약 2.5 m 틀린 것이 원인이었다([레이더 교차검증](#레이더-교차검증과-1213-시작-위치)).

## 목표

연구실은 Spot 으로 녹화한 항법 데이터셋에 센서별 GT 궤적이 필요하다. 방법은 PALoc([JokerJohn/PALoc](https://github.com/JokerJohn/PALoc))이다. odometry 와 건물 TLS(지상 레이저 스캔) 지도에 대한 scan-to-map ICP 를 GTSAM factor graph 로 합친다. 우리 데이터에서는 그대로 돌리면 실패했다(크래시, 복도 수 m 드리프트, 계단에서 아래층으로 재정합). 이 저장소는 무엇을 바꿨고 결과를 어떻게 확인했는지를 담는다.

## 한 일

<p align="center">
  <img src="docs/figs/pipeline_detail.png" width="900" alt="상세 파이프라인"/>
</p>

1. **크래시의 원인: NaN 점.** FAST-LIVO2, PALoc, R3LIVE 가 같은 bag 에서 모두 실패했다. bag 을 오프라인으로 검사하니 Ouster 무반사 점이 0 이 아니라 NaN 으로 들어 있었다. NaN 은 blind 필터를 통과하고(NaN 비교는 항상 거짓) 다운샘플을 무너뜨린다(스캔당 10,668 → 288 점). NaN 을 0 으로 바꾼 `_clean.bag` 으로 FAST-LIVO2 오차 25 km → 0.25 m, PALoc 크래시 5번 중 4번 → 0번. 이전에 튜닝으로 찾은 LiDAR 시간 오프셋(−0.08 s)은 고장에 맞춘 값이었고, 자이로-LiDAR 회전으로 따로 잰 값은 0 이었다.
2. **Front-end 교체: 번들 FAST-LIO2 → FAST-LIVO2.** 후보 3개(FAST-LIO2, R3LIVE, FAST-LIVO2)를 같은 조건으로 돌려 FAST-LIVO2 만 계단 층 전환(+4.2 m)을 일관되게 재현했다. PALoc 에 붙이기 위해 입력 규약 4개(body 프레임 스캔, LiDAR 종료 시각 스탬프, 공분산 채우기, 공분산 블록 순서)를 맞추는 어댑터를 만들었다([`patches/fast_livo2_ros2/`](patches/fast_livo2_ros2/)). 입력 odometry 의 GT 대비 오차: CorriLoop 2.0 → 0.17 m, BiCorridor 2.35 → 0.20 m (LIO 모드).
3. **PALoc ROS2(Humble) 포팅.** ROS 계층만 호환 shim(`ros1_compat.hpp`)과 기계 변환 생성기(`gen_paloc_ros2.py`)로 바꿨고, 생성기는 GTSAM / PCL / Open3D 코어를 건드리지 않는다. 12F / 1213 에서 ROS1 빌드와 궤적 차이 0.0 cm. FE 와 BE 가 한 ROS2 컨테이너에서 돈다.
4. **Back-end 가드 3종.**
   - *로컬맵 z 자르기(±2.5 m)*: PALoc 은 TLS 로컬맵을 xy 로만 잘라서 똑같이 생긴 아래층이 ICP 대상이 됐다. 현재 층으로 제한하는 것만으로 BiCorridor APE 15.8 m → 0.29 m. 2.5 m 는 층고 4.2 m 에서 나온 값이다.
   - *루프 높이 차 한도(2 m)*: PALoc 에 원래 있던 검사인데 기본값 10 m 가 12F↔13F 루프를 통과시켰다. 2 m 로 BiCorridor 층간 루프 90건 → 0건.
   - *지도 factor 보정량 한도(jump gate)*: odometry 예측 대비 보정이 z 0.3 m / xy 1.5 m / 1.7° 를 넘는 지도 factor 는 버린다.
   이 셋은 크기 임계값이다. 알려진 실패 경로를 막는 장치이지 확률 판정이 아니며, 복도 축(퇴화 방향)으로 미끄러진 정합을 이상치와 구분하지 못한다.
5. **궤적 전체로 초기 자세 판정.** 스캔 하나로는 복도 방향으로 밀린 자세나 180° 돌린 자세를 구분할 수 없다. 누적한 odometry 점군 전체를 TLS 지도에 얹어 (앞뒤, 좌우, yaw) 격자로 채점하도록 바꿨다. 2026 두 시퀀스 모두 지도에 안착(12F 지도 factor 수용 69 → 1140건).
6. **2026 카메라 ON.** 기본 설정으로 카메라를 켜면 odometry 가 약 10배 나빠졌다(반사 바닥에 비친 조명, 노출 추정). 노출 추정 OFF, 이미지 점 공분산·outlier 한도 100 으로 1213 FE odometry 오차(TLS 앵커 궤적 대비, t ≥ 45 s)가 36.0 cm(LIO) → 16.8 cm, 12F 는 동등(12.5 대 13.3 cm).
7. **TLS 지도로 독립 검증** — 4 시퀀스 × 3 조건, GaRLILEO GT 궤적도 같은 잣대로 채점([결과](#결과)).
8. **레이더 도플러 교차검증** — 1213 시작 위치 오차를 찾아 고침([아래](#레이더-교차검증과-1213-시작-위치)).
9. **BTC 루프 검출 평가**(조교님 제안) — 오프라인과 PALoc 그래프 안에서([아래](#btc-루프-검출)).

## 결과

심판은 TLS 지도다. 조건: ① 원본 PALoc(번들 FAST-LIO2 + 원본 BE) ② FE 만 교체 ③ FE 교체 + BE 가드.

| 시퀀스 (모드, 조건당 런 수) | 조건 | TLS 벽 찾은 비율 | 벽 오프셋 중앙값 | 지도→TLS 30 cm 이내 | 참고: GT 대비 APE |
|---|---|---|---|---|---|
| CorriLoop (LIO, n=5) | ① / ② / ③ | 100 / 100 / 100 % | 9.3 / 3.1 / 3.0 cm | 90 / 94 / 94 % | 0.33 / 0.12 / 0.10 m |
| BiCorridor, 계단 (LIO, n=5) | ① / ② / ③ | 49 / 54 / 100 % | 9.4 / 3.7 / 2.4 cm | 61 / 45 / 94 % | 3.42 / 15.4 / 0.11 m |
| 12F (카메라 ON, n=1) | ① / ② / ③ | 100 / 94 / 100 % | 2.4 / 10.9 / 1.8 cm | 95 / 69 / 94 % | GT 없음 |
| 1213, 계단 (카메라 ON, n=1) | ① / ② / ③ | 47 / 47 / 97 % | 3.3 / 3.7 / 2.3 cm | 94 / 84 / 95 % | GT 없음 |

n=5 는 런들의 중앙값. 1213 ③ 은 9월 공식 런(완화 jump gate, 루프 점수 한도 0.15).

- ③ 은 GT 없이도 네 시퀀스 모두 통과한다. ①·② 는 계단 시퀀스에서 층을 잃는다.
- 12F 는 ① 도 통과한다. 원본이 항상 나쁜 것은 아니다.
- 같은 TLS 잣대로 재면 GaRLILEO GT 궤적과 우리 궤적은 동급이다(벽 σ 2.3–2.4 대 2.7–3.1 cm). "GT 대비 0.10 m"는 두 궤적의 차이이지 우리 오차의 상한이 아니다.
- 번들 FAST-LIO2 가 나쁜 것은 TLS·레이더로도 확인된다. 원인은 못 찾았다. 온라인 extrinsic 추정을 켜면 CorriLoop 은 1.01 → 0.49 m 로 줄지만 BiCorridor 는 무너진다. 저자의 FAST-LIO2 설정이 있어야 재현할 수 있다.

<p align="center"><img src="docs/figs/ablation_3arm_n5.png" width="900" alt="세 조건의 GT 대비 APE, 런별"/></p>
<p align="center"><img src="docs/figs/tls_wall_overlay_4seq.png" width="900" alt="누적 지도 vs TLS 벽 단면"/></p>
<p align="center"><img src="docs/figs/false_loops_interfloor.png" width="700" alt="BiCorridor 층간 가짜 루프 90건 → 0건"/></p>

### 레이더 교차검증과 1213 시작 위치

- 레이더 도플러 자기 속력은 궤적 속력과 1–2 % 이내로 맞는다(전진 속도 차 RMS 4–5 cm/s). 독립 속도계로 쓸 수 있다.
- 1213 첫 복도(0–40 s): 레이더는 FE odometry 편이었다(비 0.98–0.99). PALoc 출력이 20–40 s 에 17–18 % 덜 갔다.
- TLS 확인: odometry 궤적을 스케일 변경 없이 2.5 m 밀면 스캔 점의 86 % 가 TLS 10 cm 이내, PALoc 자세는 76 %.
- 원인은 **PALoc 시작 위치가 복도 방향으로 약 2.5 m 틀린 것**이다. 퇴화 방향이라 지도 정합이 고치지 못하다가 교차 복도에서 끌려와 맞춰졌다.
- 시작 자세를 고쳐 다시 돌린 결과(1런): 첫 복도 PALoc ÷ 레이더 비 0.82–1.08 → 0.96–1.01, 45 s 이후 궤적은 기존 공식 런과 중앙값 1 mm 차, **표준 jump gate 로 통과**(지도→TLS 4.1 cm, 30 cm 이내 95.8 %). 9월에는 완화 가드가 필요했다.

<p align="center"><img src="docs/figs/radar_1213_first_corridor.png" width="900" alt="1213 첫 복도 레이더·odometry·PALoc 비교"/></p>
<p align="center"><img src="docs/figs/radar_vs_trajectories.png" width="900" alt="10 초 창별 궤적/레이더 이동거리 비"/></p>

### BTC 루프 검출

[BTC](https://github.com/hku-mars/btc_descriptor) 를 PALoc 의 반경 검색 루프 후보 대신 넣어 봤다(조건당 1런, BTC 후보는 과거 서브맵만으로 미리 계산, PALoc 루프 ICP 로 재검증).

- 단독으로는 이 건물에서 오검출이 대부분이다. 12F·13F 가 같은 모양이라 두 층 시퀀스마다 다른 층 매칭 102건, 대칭 복도는 맞은편과 묶인다.
- 튜닝 전 BTC 를 그래프에 넣으면 네 시퀀스 중 셋이 망가진다(CorriLoop APE 16.1 m). 튜닝 후 PALoc 거리·높이 게이트를 붙여도 CorriLoop 은 틀린 루프 하나(복도 방향 5.3 m 이동)가 두 게이트와 ICP 를 다 통과해 무너졌다.
- 루프 보정량 한도(1.5 m, 지도 factor 한도와 같은 값)를 더하면 네 시퀀스 모두 기존 수준으로 돌아온다. **기존보다 나아진 시퀀스는 없다.** 사전 지도 factor 가 이미 궤적을 잡고 있기 때문이다. 1213 에서는 0.15 한도 없이 루프 2건을 건졌다(1런, 2건; 그중 하나는 1.04 m 보정을 요구했고 따로 검증하지 않았다).

<p align="center"><img src="docs/figs/btc_arms_planview.png" width="800" alt="루프 검출 4조건 × 4시퀀스"/></p>

## 한계

1. 12F / 1213 은 GT 가 없다. TLS·레이더 간접 검증이다.
2. TLS 기반 지표는 복도 진행 방향 오차를 못 본다. 1213 시작 위치 오차를 9월 내내 놓친 이유다. 12F 는 레이더 비가 정상이라 같은 징후가 없다.
3. 1213 루프 점수 한도 0.15, 12F 초기 자세 수평화는 시퀀스별 손질이다.
4. PALoc 이 보고하는 공분산은 실제 오차의 약 1/5 이다. 전역 ×5 배율이 1차 처방이고 적용하지 않았다.
5. z 의 느린 흔들림: 실제 몸통 높이 변동 약 0.5 cm, 추정 약 1.2 cm.
6. PALoc 실행 간 편차(BiCorridor 5런 0.10–0.19 m).
7. 번들 FAST-LIO2 가 나쁜 이유 미규명.
8. 레이더 시간 오프셋·extrinsic 은 정밀 캘리브가 아니다. 2025 리그의 레이더 extrinsic 은 없다.

하지 않은 것: 퇴화 방향 인지 χ² 지도 factor 게이트(프로토타입 [`patches/paloc_ros2/patch_paloc_degen_gate.py`](patches/paloc_ros2/patch_paloc_degen_gate.py), 기본 꺼짐, 시작 위치 수정 후 재평가 안 함), 레이더 속도 factor, 바닥 평면·다리 운동학 높이 factor, 실외 실험.

## 저장소 구성 · 재현

구성과 공식 런 설정 표, 재현 절차는 [영문 README](README.md#repository-layout) 를 따른다. 요약:

- `patches/` — PALoc ROS1 diff, ROS2 포팅 생성기·shim·생성 후 수정분, FAST-LIVO2 어댑터, BTC 수정·오프라인 드라이버 (라이선스는 [`patches/README.md`](patches/README.md))
- `configs/` — 공식 런에 쓴 FE·PALoc·BTC yaml 과 컨테이너 실행 스크립트
- `docker/` — Dockerfile 과 의존성 설치 스크립트
- `tools/` — 분석·진단 파이썬 스크립트. `UROP_ROOT=/path/to/UROP` 로 데이터 위치 지정
- **데이터는 포함하지 않으며 공개 데이터가 아니다**(Spot bag, TLS 지도, 캘리브레이션, GaRLILEO GT 는 연구실·데이터셋 저자 소유).

## 감사

- 과제와 데이터, 피드백을 주신 서울대 RPM Lab 김아영 교수님, 양우성 조교님.
- 2025 Spot 시퀀스와 GT 를 만든 GaRLILEO 데이터셋 저자들.
- 업스트림 코드: [PALoc](https://github.com/JokerJohn/PALoc), [FAST-LIVO2](https://github.com/hku-mars/FAST-LIVO2) 와 [ROS2 포트](https://github.com/VIS4ROB-lab/FAST-LIVO2-ROS2), [BTC](https://github.com/hku-mars/btc_descriptor), [GTSAM](https://github.com/borglab/gtsam), [Open3D](https://github.com/isl-org/Open3D).

## 라이선스

직접 작성한 코드와 문서는 MIT([LICENSE](LICENSE)). `patches/` 아래 파일은 서드파티 코드를 수정하거나 파생한 것이라 각 업스트림 라이선스를 따른다([`patches/README.md`](patches/README.md)).
