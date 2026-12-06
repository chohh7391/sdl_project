# 2단계: 30회 실기 워크플로 (재배치 + Transfer + 툴 교체 + Stir)

리비전 2라운드(Access-2026-51865), Reviewer 1 "Repeatedly evaluate physical multistep workflows involving tool
changing and obstacle rearrangement"에 답하는 실험. 1단계(하드웨어 점검)는 [TOOL_CHANGE.md](TOOL_CHANGE.md).

## 한 run의 흐름

비커 셋 `beaker1`, `beaker2`, `beaker3`(tag 0/1/2, 표 `three_beakers.yaml`). 명령은 "Transfer *g* g from D to
E, then stir E". D, E와 남은 하나(O)는 run마다 미리 정한 배치표에서 온다.

| 단계 | 무엇 | 누가 | 상태 |
|---|---|---|---|
| perceive | 세 비커 위치 (NUC 인식, `measure_vessels.py beaker1 beaker2 beaker3`) | NUC + 노트북 | 인식 launch·표·기본 토픽 됨 |
| decide | XDL 생성·검증 → Action Reasoner(툴) → 재배치 규칙(막는 물체, 목표 zone) | rci-pc (LLM) | **미정** (아래 D3) |
| rearrange | O(또는 D)를 zone으로 pick-place | rci-pc cuTAMP → 재생 | **플래너 확장 필요** |
| receiver_to_scale | E를 저울 pan으로 pick-place (규칙이 E를 stirrer zone으로 보낸 경우와 합쳐짐) | 같음 | **플래너 확장 필요** |
| transfer | D를 집어 저울 위 E에 무게로 붓고 제자리 | rci-pc cuTAMP → `sdl_beaker_transfer` | 있음(이름 일반화 필요); `held_vessel_relay source:=D` |
| tool_to_rod | `tool_change.py change ag95 stir_rod` | 노트북 | 됨 (1단계) |
| stir | `stir.py --vessel E --rod-length 0.350 --depth 0.005` | 노트북 | 됨 (12-06 case A, 아래) |
| tool_to_ag95 | `tool_change.py change stir_rod ag95` | 노트북 | 됨 |
| log | `run_NNN.json` → `workflow_stats.py` | 노트북 | 형식·분석 됨, 드라이버 미작성 |

## 플래너 확장 설계 (rci-pc, Isaac Sim + cuTAMP)

지금 실기 계획은 비커 두 개로 굳어 있다: `beaker`(= beaker1, 받침 위, 붓는 쪽)와 `beaker2`(저울 pan 위, 받는 쪽)
(scene `isaacsim/scripts/standalone/task.py`, env `TAMP/tamp/src/orchestration/registry.py`·`envs/utils.py`,
`scripts/trials/trial_driver.py`, `score_real_trajectories.py`, `plan_remote.sh`). 플래너도 **실물 이름**을 그대로 쓴다:
`beaker1`, `beaker2`, `beaker3`이 각자 인식된 자리에 서고, 단계마다 무엇을 집고 무엇이 받는지를 env가 정한다
(나머지는 정적 장애물). 로그·플랜·재생 어디서나 같은 이름이 같은 비커를 뜻한다.

| 단계 | 집는 것 (movable) | 받는 것 | 정적 장애물 |
|---|---|---|---|
| rearrange | O (또는 D) | — (zone의 자리) | 나머지 둘 |
| receiver_to_scale | E | — (저울 pan) | 나머지 둘 |
| transfer | D | E (pan 위) | O |

필요한 변경:
1. **scene**: 플래너의 `beaker`를 `beaker1`로, 셋째 비커 `beaker3`(+ 태그 plate) 추가; 어느 비커든 단 위나 pan 위에
   설 수 있게(지금은 `beaker2`만 pan, `beaker`만 받침); 받침(`riser`)을 세 비커가 놓이는 **넓은 단(platform)** 으로
   (`SDL_BEAKER_RISER_*`, `SDL_RISER_XY`). 이름이 박힌 곳(약 10군데)을 세 이름으로 일반화.
2. **env `place_real`**: movable 하나(집는 비커), 목표 `On(<집는 비커>, goal_region)`; `goal_region`은
   `SDL_PLACE_XY`의 xy에, 지지면(platform 또는 pan) 위에 (기존 `transfer.py` `return_to`와 같은 방식, 이름은
   허용오차 표 때문에 `goal_region` 재사용). transfer는 `from_vessel`/`to_vessel`을 받아 D·E를 고르고, 남은 비커와
   plate를 정적으로 둔다.
3. **trial_driver / 녹화 / 점수**: `place_real` 결과 판정(놓인 위치), 점수에 pick-place 모드(붓기 기준 없음).
4. **plan_remote.sh**: `--step place|transfer`, `--object`/`--from`/`--to`(beaker1/2/3), pick-place 결과는
   `sdl_trajectory_replay`로 재생(그리퍼 이벤트로 구간을 자른다, 붓기 없음).
5. `set_tamp_env`가 ground_truth에서 시뮬레이터가 보고하지 않은 물체를 원점에 둔 채 계획하는 문제
   (`tamp_server.py:1250-1268`)를 새 이름에 대해 막는다.

검증은 rci-pc에서 Isaac Sim을 돌려야 한다(노트북 GPU로는 안 된다).

### 2026-12-06 구현: place_real (커밋 안 함)

위 설계 1–5 가운데 이름 일반화 대신 **역할 이름**을 그대로 쓰는 방식으로 넣었다.
- **역할:** 옮기는 비커가 플래너의 `beaker`다. 나머지 둘은 `beaker2`, `beaker3`로 정적 장애물이다.
  실물 이름과의 대응은 `plan_remote.sh`가 정하고 출력한다.
- **바뀐 파일:**

| 어디 | 무엇 |
|---|---|
| `envs/place.py` (새 파일) | `place_real` 환경. `beaker`를 집어 `SDL_PLACE_XY`에 놓는다. 그 자리의 받침(저울 팬, 또는 `SDL_RISERS` 중 하나)은 장면에서 찾는다. 벤치는 거절한다. 목표는 `On(beaker, goal_region)` + `HandEmpty`이고 붓기는 없다. |
| `envs/constants.py` | `extra_risers()` (`SDL_RISERS="riser_NAME:cx,cy,dx,dy,h;..."`), `place_xy()` (`SDL_PLACE_XY`) |
| `envs/utils.py`, `orchestration/registry.py` | 받침 엔티티, `place_real` 등록, `transfer_real_beakers`·`place_real`의 resolve에 `SDL_RISERS` 추가 |
| `isaacsim/.../task.py` | `SDL_RISERS` 받침을 정적 prim으로 만든다. `beaker2`와 장애물 비커는 **자기 아래에 있는 받침**(팬, `riser`, `SDL_RISERS`, 아니면 벤치) 위에 선다(`_stand_vessels`). 받침 모서리에 걸치면 거절한다. transfer에서는 팬 위의 beaker2가 예전과 같은 자리·높이에 선다. |
| `tamp_server.py` | `transfer_real_beakers`·`place_real`에서 시뮬레이터가 보고하지 않는 엔티티가 있으면 계획을 거절한다. 위 5번이다. 예전 거절 코드는 인식 분기에 붙어 있어서 실제로는 걸리지 않았다. |
| `trial_driver.py` | `place_real` 결과 판정: 놓인 중심이 `SDL_PLACE_XY`에서 ±15 mm 안이고 서 있는지 |
| `layout_log.py` | `riser_*`를 레이아웃으로 읽는다 |
| `record_transfer_real.sh` | `SDL_PLACE_XY`가 있으면 task를 `place_real`로 바꾼다 |
| `score_real_trajectories.py` | 놓기 모드: lip·기울기 검사를 빼고, return 검사 대신 place 검사를 한다 |
| `plan_remote.sh` | `--move NAME --place X,Y`, `--risers` |

- **`--risers`:** box 위에도 팬 위에도 없는 비커마다 80×80 받침(`RISER_SIDE_M`)을 그 비커 아래에 둔다. 높이는 box와 같은 `SDL_BEAKER_RISER_M`이다. `--place` 자리가 팬 밖이면 그 자리에도 하나 둔다. 받침끼리 겹치면 거절한다.
- **재생:** `--move`는 기록된 궤적을 그대로 재생한다(`sdl_trajectory_replay`).
- **알려진 한계:** 집힌 비커의 태그 판은 플래너에서 시작 자리의 정적 판으로 남는다(transfer와 같다). 실물에서는 비커와 함께 움직이지만 운반 중의 판은 모델에 없다.
  C에서 E를 저울에 놓은 뒤 판 방향은 놓는 자세의 yaw에 달려 있어서, −90°로 두기로 한 결정이 지켜진다는 보장이 없다.

**rci-pc 시험 (2026-12-06, `--assume`, 로봇 안 움직임).** 공통 조건:
- 저울 팬 (0.37, 0.31), 본체 +x
- box (0.334, −0.300), 160×80, 높이 37
- 80×80 받침, 높이 37
- rack 둘
- 시드 0, 1

결과: `~/real_cell_runs/sweep_20261205/placegrid*.{sh,out,csv}`, `case_c_and_transfer.{sh,out}`

| 시험 | 계획 | 비고 |
|---|---|---|
| B: O (0.48, −0.30) → (0.46, 0.00) | 0/2 | 놓는 자리 IK 0/1024 |
| B: O (0.52 / 0.56, −0.30 / −0.22) → (0.46, 0.00) | 0/8 | 같은 이유 |
| B: O (0.48, −0.30) → (0.42, ±0.10) | 0/4 | 집기 접근 IK 실패(예외) |
| B: O (0.48, −0.30) → (0.50, −0.10) | 0/2 | |
| **B: O (0.48, −0.30) → (0.50, 0.10)** | **2/2** | 시뮬 실행 성공, ACCEPT. 놓인 오차 1.8 / 7.0 mm |
| **C: E (0.48, −0.30) → 팬 (0.37, 0.31)**, O는 받침 (0.50, 0.10) | **1/2** | ACCEPT 1개(2.8 mm). 시드 0은 플래너 예외 |
| **B 다음의 붓기**: D box, E 팬, O 받침 (0.50, 0.10), `--risers` | **2/2** | ACCEPT, lip 5.8 / 9.7 mm |

- **받침 위 집기 지도는 낙관적이었다.** 12-05 집기 지도는 box 없이 돌렸다. box와 D가 있으면 가운데 구역 (x 0.42–0.50, y ±0.10)에 놓기가 훨씬 어렵다.
  - −y 쪽 접근은 box·D와 O가 떠난 받침에 막힌다.
  - +y 쪽은 저울에, +x 쪽은 도달 거리에 막힌다.
  - 지금 확인된 주차 자리는 (0.50, 0.10) 하나다.
- **놓은 뒤 판 방향.** 잡은 순간부터 놓을 때까지 비커가 z축으로 돈 각도는 FK로 쟀다.
  - B: −26°, −14°
  - C: +69°. E의 판이 +90°에서 **+159°**로 돌아 저울 본체의 로봇 쪽 끝 위로 간다.
  - 고치는 방법은 둘이다. 채점기가 놓인 판 방향·위치를 계산해 시드를 고르거나, 플래너의 놓기 yaw를 제한한다(cuTAMP 수정).
  - **2026-12-06 저자 결정: 시드를 판으로 고른다.** `score_real_trajectories.py`의 놓기 모드가 판을 검사한다.
    - 계산: 판의 최종 방향은 (`SDL_TAG_PLATES`의 `beaker` 방향) + (FK로 잰, 잡은 순간부터 놓을 때까지 비커가 z축으로 돈 각도)다.
      판 중심은 놓인 비커 중심에서 110 mm, 판 크기는 88 mm 정사각형이다.
    - 거절하는 경우는 둘이다.
      - 판 높이(놓인 받침 윗면) 이상인 물체와 겹칠 때: 저울 본체, 떠난 받침, `SDL_RISERS`, rack, 다른 비커, 같은 높이의 다른 판.
      - 팬 위에 놓을 때 판 방향이 `--plate-on-pan`(기본 −90°)에서 `--plate-tol`(기본 30°)보다 벗어날 때.
        이때는 저울 본체와의 겹침은 따로 보지 않는다. ±90°에서도 판 안쪽 34 mm는 본체 위에 걸리기 때문이다.
    - `--no-plate`로 끌 수 있다.
    - 위 시험에 적용한 결과:
      - B 2개는 O의 판이 +90°에서 시작해 +64° / +76°가 되어 저울 본체 옆면에 걸려 거절됐다.
      - C 1개는 +159°라 거절됐다.
    - rci-pc 판 검사 포함 시험(`sweep_20261205/plate_yield.{sh,out}`):
      - **B, O 판 0°에서 시작: 2/2 ACCEPT.** 판이 −29° / −19°로 끝나 저울에서 떨어진다.
      - **C, E 판 +90°에서 시작, 시드 0–5: 계획 2/6, ACCEPT 0.** 돈 각도는 +19° / +41°, 판은 +109° / +131°였다.
      - C 계획 실패 4개의 내역: 운반 중 손목 뒤집힘 가드 2개(171°), 집기 접근 IK 1개, 놓기 접근 IK 1개.
    - 앞 실행까지 합치면 C는 계획 3/8이다. 세 계획 모두 비커가 **+19…+69° 같은 쪽으로** 돌았다.
      그래서 E를 놓을 때 판을 약 −135°로 두면 −90° ± 30° 안에 들 가능성이 있다(3개라 아직 확인 아님).
      다만 그 판은 box 모서리 가까이(판 중심 (0.40, −0.38))에 온다.
    - **−135°에서 시작한 C (시드 0–7, `plate_c135.{sh,out}`): 계획 6/8, 판 검사 통과 4/8.**
      - 통과한 판: −69°, −69°, −78°, −76°.
      - 거절된 판: −53°, −35° (각각 −90°에서 37°, 55°).
      - 계획 실패 2개는 집기 접근 IK 실패였다.
      - C는 E를 판 −135°로 놓고 시드 여러 개 중에서 고르면 된다.

## 결정이 필요한 것

- **D1 단(platform).** AG-95 수평 측면 파지는 손목 몸체가 파지점보다 약 58 mm 아래로 내려와서, 벤치 위
  비커는 못 잡는다(지금 beaker1이 70 mm 받침 위에 있는 이유). 세 비커가 랜덤으로 놓이는 범위와 "범위 밖" 주차
  zone 전체가 **약 70 mm 높이의 단** 위여야 한다. 단의 크기·위치(로봇 base 기준), 저울과의 거리.
- **D2 실기 grid.** 원고의 규칙은 12칸 grid(G1·G2 양옆, G3–G7·G8–G12 앞 두 줄; 시뮬 한 칸 30 cm)에서 "막는다"를
  판정한다. 실기 단 위에 같은 위상의 grid를 몇 cm 칸으로 깔지, 어느 칸이 저울(=stirrer zone)·workspace edge·
  open area·plate zone인지. 배치표 30개는 이 grid 위에서 경우별로 나눠 만든다.
  - **2026-12-06 저자 결정: "막는다"는 +x 통로 규칙으로 판정한다** ([blocking_rule.py](blocking_rule.py)).
    - X가 D를 막는다 ⇔ X 중심이 D보다 +x 쪽이고 |y_X − y_D| < 0.13 m.
    - 0.13은 플래너의 툴체인저 반경 0.09(아직 임시값)와 받침 반변 0.04의 합이다.
    - O가 막으면 B(O를 범위 밖으로), E가 막으면 C(E를 저울로), 아무것도 안 막고 E가 저울 위면 A다.
    - 판정은 선언한 규칙이다. 플래너가 실제로 못 잡는지와는 다르다.
      12-05/06 배치 연구의 76개 계획 중 71개가 앞에 무엇이 있든 D를 −y 쪽에서 잡았다.
    - 시뮬 parser의 규칙("D에서 20 cm 안")은 D 옆·뒤(+y, −x 쪽)도 막는다고 본다. 이 규칙은 앞쪽만 본다.
    - 배치표는 각 비커를 통로 경계에서 2 cm 이상 떼어 둔다. 인식 오차로 판정이 뒤집히지 않게 하려는 것이고,
      가까우면 스크립트가 표시한다.
    - 배치 연구(`~/real_cell_runs/sweep_20261205/`) 결과:
      - 검증 V1(O가 x 0.40–0.52, y ±0.10 구역의 받침 위)은 10/10 A.
      - V2의 box 앞·옆 네 자리는 4/4 B였다. 그중 (0.34, −0.20)은 경계에서 6 mm라 배치표에는 못 쓴다.
- **D3 LLM 부품.** XDL 생성기·validator·Action Reasoner·규칙을 실험 루프에서 실제로 돌린다면 공저자의
  `LLM_module` 전체가 필요하다(받은 tarball은 4 GiB에서 잘려 `LLM_module/runs` 일부가 없다). 돌릴 곳은 rci-pc.
- **D4 툴 대응.** Action Reasoner는 Stir에 `dh3`를 고른다. 실기에서 `dh3`는 막대 툴, E를 저울로 옮기는 것은
  AG-95로 대응한다고 원고에 적는다.
- **D5 셋째 태그.** `beaker3`용 tag36h11 id 2 (70 mm) 인쇄와 태그 마운트 하나 더.
- **D6 Magbot 두께.** 이제 AG-95가 15 mm adapter 대신 Magbot(master+slave) 위에 달린다. 플래너의 그리퍼
  오프셋(`SDL_GRIPPER_FLANGE_M`)과 MoveIt 모델이 그 두께를 알아야 한다.
  - **2026-12-02 길이 반영.** 터치오프로 잰 플랜지 면 → 조 끝이 371.6 mm다.
  - 들어간 값:
    - 플래너 0.1716, 반경 0.09
    - 코어 디스크립션 0.1708
    - pour controller `grasp_depth` 0.4416
    - 상세는 README "Magbot 툴체인저"
  - **2026-12-04 D435 링 마운트.** 예전 4 mm 링 대신 6 mm 링(`hardware/d435_ring_mount`)이 플랜지와
    어댑터 사이에 들어가 스택이 6 mm 길어졌다(위 371.6 mm는 링 없이 잰 값). 링을 끼운 동안의 값:
    - 플래너 0.1776, 코어 디스크립션 0.1768
    - pour controller `grasp_depth` 0.4476, `hand_boxes` z +6 mm
    - 두 툴 결합 자세 +2 mm z(`tool_rack.yaml` 머리말; 원래 자세는 4 mm 링을 끼운 채 teach했다)
    - 링을 빼면 모두 되돌린다. 올린 결합 높이와 카메라–포크 간격은 실기 미확인.
  - **남은 것:**
    - 반경 실측(지금 0.09는 임시값)
    - pour dry run으로 `grasp_depth` 확인
    - 원격 플래닝 PC에 이 변경이 들어간 checkout

## 세 비커 D→E transfer (2026-12-04, 첫 실기 준비)

**배치** (base 기준, 저자와 정함)
- 받침 막대 200 × 70 × 72 mm: 중심 (0.354, −0.295), 예전 자리 그대로. **D는 막대 위**(옆으로 잡으려면 높이가 필요), O는 막대 위나 테이블 위.
- 저울: pan 중심 **(0.43, 0.25) 근처**, 몸통은 −x 쪽. 예전 (0.520, 0.320)은 AG-95 거치대에서 −x 126 mm로 빠지는 길(x 0.55–0.71, y 0.28–0.35)에 걸린다. 놓은 뒤 pan 중심을 재서 `--pan`으로 준다.
- 비커 A/B/C = beaker1/2/3 = tag 0/1/2, 각자 태그 마운트 위(`hardware/apriltag/tag36h11_board_beakers_ABC_a4*.pdf`, `hardware/tag_mount`).
- 플래너에서 D는 `beaker`, E는 `beaker2`, O는 `beaker3`(장애물). 두 툴 거치대도 장애물(`SDL_RACK_BOXES`, `record_transfer_real.sh` 기본값).

**고정 카메라 위치** (손목 카메라가 없는 동안의 지름길)
1. 보드(A4 6태그)는 2026-12-04 저자가 붙였다: 글씨가 로봇 base에서 바로 읽히게, **긴 변의 가운데가
   base (0.3, 0)**, 테이블 z −0.013. 그래서 보드 중심은 **(0.405, 0.0)**, 보드 x축은 로봇 쪽(**yaw 180°**),
   11/13/15 열이 로봇에 가깝고 10/11 줄이 −y 쪽이다(저자 사진 + 확인). `board_place.py`의 기본 자리
   (0.349, −0.005, yaw 0)가 **아니다**. 다시 붙인다면 그 위치를 재서 아래 `--center`/`--yaw`를 바꾼다.
2. PN64: `ros2 launch sdl_cell_bringup perception_nuc.launch.py objects_config:=$(ros2 pkg prefix --share cho_camera_calibration)/config/board_detect.yaml wrist:=false`
3. 노트북:
   ```bash
   PYTHONNOUSERSITE=1 python3 static_cameras.py --center 0.405,0 --yaw 180 \
     --camera side_1=/side_1/detections=/side_1/left/camera_info \
     --camera side_2=/side_2/detections=/side_2/side_2/infra1/camera_info
   ```
   재투영 1 px 안쪽, 태그 3개 이상이면 출력된 root 자세를 `ros2_cell_ws/src/sdl_cell_bringup/config/real/camera_extrinsics.yaml`에 넣는다.
4. 보드를 떼고 PN64를 `three_beakers.yaml`(기본값)로 다시 띄운다.

**계획과 재생** (단계마다 저자가 채팅으로 진행을 허락한 뒤 실행한다)
1. AG-95 장착: `tool_change.py change stir_rod ag95 --home` 등. 팔은 tool-change home에서 끝나고,
   계획도 그 자세에서 시작한다(`SDL_HOME_ARM`, 아래).
2. 계획(팔은 안 움직인다):
   ```bash
   scripts/real_cell/plan_remote.sh --perceive --from beaker1 --to beaker2 --pan X,Y --no-recover --posture-warn 0 1 2 3
   ```
   채점 결과에서 고를 시드와 그 시드가 자세 범위를 넘은 양(`past the envelope: posture(...)`)을 저자에게 보인다.
3. RViz(monitor.sh)에서 고른 계획의 경로를 저자와 본다. 측면 카메라 마운트, 두 툴 거치대, 셋째 비커 옆을
   어떻게 지나가는지 확인한다.
4. 재생: 저자가 허락하면 2번이 출력한 재생 명령을 실행하고, 그 옆에서 아래 relay를 띄운다.
   ```bash
   ros2 run sdl_cell_tasks held_vessel_relay --ros-args -p source:=beaker1     # D를 held_beaker로
   ```
- `--no-recover`: 손목 카메라가 떨어져 있는 동안은 가려진 비커를 찾으러 가지 못한다.
- `--posture-warn` (저자 결정, 2026-12-04): 자세 필터(`held_posture_envelope.json`)는 15 mm 어댑터 시절 계획들의
  범위라, 157 mm 길어진 Magbot 스택으로 비커를 드는 계획은 모두 벗어난다. 그래서 거절하지 않고 넘은 양만 보이고,
  3번 RViz 확인과 단계별 재생으로 대신 지킨다. 측면 카메라 마운트를 플래너 장애물로 넣으면 다시 생각할 것.
- 시작 자세: 원고 시뮬의 시드별 랜덤 home(±10°)은 Magbot 스택이면 AG-95를 벤치에 박는다(시드 0은 45 mm 안쪽,
  시뮬 팔이 튀어 j5 −14 rad). `record_transfer_real.sh`가 `SDL_HOME_ARM`을 `tool_rack.yaml`의 home으로 정해
  모든 시드가 거기서 시작한다. 원고 시뮬 실행에는 영향이 없다.
- rci-pc 시험(가짜 배치 D (0.41, −0.295), E pan (0.43, 0.25), 셋째 (0.29, −0.295)):
  - `~/real_cell_runs/three_test_20261204-152556`: beaker3가 막대 위 z 0.094로 서고 태그 판 셋이 놓이는 것까지 확인.
  - `~/real_cell_runs/three_test_20261204-190010`: 시드 0–3 모두 계획 20–48 s, 시뮬 실행 성공, 립 오차
    12.3–21.0 mm, 비커 복귀 0.7–3.5 mm. 넷 다 자세 범위만 넘었다(j2 +0.15–0.36, j3 +0.08–0.48, j5 +0.16–0.27 rad).
  - `~/real_cell_runs/20261204-201221`: 같은 배치를 카메라 없이 `plan_remote.sh --assume`(시험 전용, 재생 거절)으로
    끝까지: 계획 4/4, 채점 통과 3(시드 1은 립 22.8 mm로 탈락), 최선 시드 2(립 8.3 mm), 물 30 g
    `sdl_beaker_transfer` 트리가 오프라인으로 만들어짐(clock x4: bringup 속도 배율 0.25). 로봇은 움직이지 않았다.
    ```bash
    scripts/real_cell/plan_remote.sh --assume beaker1=0.41,-0.295,0.059,-90 --assume beaker2=0.43,0.25,0.079,90 \
      --assume beaker3=0.29,-0.295,0.059,-90 --from beaker1 --to beaker2 --pan 0.43,0.25 --posture-warn \
      --material liquid --grams 30 0 1 2 3
    ```

## Case A 첫 실기 (2026-12-06, 저자와 함께)

**결과.** 한 흐름이 실물에서 처음부터 끝까지 한 번 이어졌다: 인식 → 계획 → transfer(물 30 g) →
AG-95→stir rod → stir 2회 → 두 툴을 거치대에 두고 home.
- 사람 개입이 한 번 있었다. 붓기 run 중에 저자가 D를 손으로 돌려 주둥이를 맞췄다(아래 "주둥이").
- run 끝의 `change stir_rod ag95` 대신 저자 요청으로 `dock stir_rod --home`(두 툴 모두 거치대)으로 끝냈다.
  stir_rod↔ag95 교체 자체는 12-05/06 왕복으로 확인돼 있다.

**배치** (인식값, base 기준)

| 역할 | 비커 | 중심 | 받침 | 계획 때 tag 판 |
|---|---|---|---|---|
| D | beaker1 | (0.3364, −0.2944), 잡기 표시 z 0.0303 | box 160×80×37, 중심 (0.334, −0.300) | −0.4° (+x). run 뒤 168.6° |
| E | beaker2 | 림 중심 (0.3778, 0.3174, 0.1537) | 저울 팬 (0.37, 0.31), 본체 +x | −87.7° |
| O | beaker3 | (0.5760, 0.0494) | 벤치(정적 장애물, 막지 않음) | −91.7° |

**띄우는 것**
1. 노트북 c7 bringup (MoveIt 포함, 바닥 상자 포함):
   ```bash
   ros2 launch sdl_cell_bringup bringup_real_cell.launch.py moveit:=true \
     fr5_config:=$HOME/sdl_ws/src/sdl_project/scripts/real_cell/fr5_stage1.config.yaml \
     floor_size:=0.78,0.84,0.10 floor_position:=0.267,0.0,-0.05
   ```
   pouring_controller는 inactive로 올라온다. yaml을 고친 뒤에는 unload → `spawner ... --inactive`로 다시 올린다.
2. c10 저울 `ros2 launch hansung_scale_driver scale.launch.py serial_no:=FTEFY2BT`, c11 `ros2 run sdl_cell_tasks scale_relay`.
3. PN64 인식(3시간 timeout): `perception_nuc.launch.py side_2_profile:=1280x720x30 wrist_profile:=848x480x30`
   (`FASTRTPS_DEFAULT_PROFILES_FILE=...fastdds_large_images.xml`, `setsid nohup timeout -s INT 10800`).
   노트북은 위치만 받는다. 이미지 뷰어는 띄우지 않는다.
4. c12 `held_vessel_relay source:=beaker1`. **계획(인식) 중에는 끈다.** 켜져 있으면 `measure_vessels`가
   discovery race로 `held_beaker`를 잡고, QoS가 달라 포즈 0개 → "not perceived: beaker1"이 된다.
   replay 직전에 다시 켠다.

**순서와 명령** (팔이 움직이는 단계는 매번 직전에 저자에게 묻고 실행했다)
1. 계획(팔 안 움직임): `~/real_cell_runs/real_A_20261206/plan_transfer_w30.sh`
   - 내용: `plan_remote.sh --perceive --from beaker1 --to beaker2 --pan 0.37,0.31 --no-recover --posture-warn --material liquid --grams 30 0 1 2 3 4 5`
   - 환경: `SDL_BEAKER_RISER_M=0.037`, `SDL_BEAKER_RISER_XY_M=0.160`, `SDL_BEAKER_RISER_Y_M=0.080`, `SDL_RISER_XY=0.334,-0.300`,
     `SDL_RACK_BOXES` 두 거치대, `SDL_GRIPPER_FLANGE_M=0.103`, `SDL_GRIPPER_YAW_DEG=90`, `SDL_GRASP_STANDOFF_M=0.010`,
     `SDL_SCALE_BODY_BEARING_DEG=0`
   - run `~/real_cell_runs/20261206-231435`: 시드 6개 계획에 약 14분(23:14:35–23:28:22). 6/6 ACCEPT, 모두 자세 범위만 넘음.
     채점 lip 최선은 seed 4(3.4 mm), seed 0은 15.8 mm.
2. 미리보기(팔 안 움직임, ros2_cell_ws를 source해야 한다):
   `preview_plan.py --full RUN/deliver/traj_realcell_seedN.csv [--spout DEG]`
   - seed 4는 side_2 stand에 −25 mm, seed 1은 side_1 stand에 −24 mm로 손목 카메라가 닿는다.
   - seed 2·3·5는 자세 범위를 j3 +2.6–3.0 rad 넘는다(팔꿈치가 크게 돈다).
   - **seed 0을 실행했다.** 손목 카메라 최소 간격 +115 mm(D), 자세 초과 j1 +0.34, j5 +0.05, j6 +0.94 rad.
3. task_params: `check_replay.py BASE --transfer --material liquid --grams 30 --home-via moveit --write-params BASE.task_params.yaml`
4. 재생(저자 허락 뒤, PN64 bag 녹화를 먼저 시작):
   ```bash
   ros2 launch cho_task_manager run_task_manager.launch.py task:=sdl_beaker_transfer robot_type:=fr5 \
     task_params:=BASE.task_params.yaml home_via:=moveit replay_speed_scale:=0.3
   ```
   결과 `Status.SUCCESS`(23:34):
   - **붓기 30.29 g** (50.0 s, 최대 기울기 54.1°, 트림 0회, 꼬리 1.42 g, 예측 1.90 g)
   - D는 잡기 전 인식 자리에서 약 3 mm 안으로 돌아왔다.
5. 툴 교체: `python3 tool_change.py change ag95 stir_rod --home`
   - 첫 시도는 움직이기 전에 "MoveIt refused the joint goal"로 멈췄다. bringup이 아직 READY가 아니었다.
     바로 다시 실행해 끝까지 됐다.
6. stir: `python3 stir.py --vessel beaker2 --rod-length 0.350 --depth 0.005`
   - rod 길이: tool0에서 25 cm(저자). tool0 = wrist3 + 0.100이므로 0.350.
   - 기본 깊이(바닥 위 15 mm)로 한 번: 팬 +0.00 g. 저자가 "1 cm 더 내려야" → `--depth 0.005`로 한 번: +0.14 g. 저자 OK.
   - 원 5바퀴, 반지름 8 mm, 경로 267 mm. E 바닥은 인식값 (0.3786, 0.3177, 0.0843).
7. 마무리: `python3 tool_change.py dock stir_rod --home`(flange 빈 채 rack home), bringup 끔.

**붓기 설정** (`ros2_cell_ws/.../config/real/pouring_controller.yaml`, 커밋 안 함)
- `grasp_depth` 0.383 (0.270 + 0.103 + 0.010), `closing_axis_in_ee` [0,1,0], `hand_boxes` ±y (z 0.2934–0.4038)
- `receiver_rim_z` 0: 림 높이는 인식값을 쓴다(0.1537)
- `lip_height` 0.075 (저자)
- `liquid.tilt_about: fingertips`: 물은 손가락 끝 쪽으로 기울인다(손목 pitch). 정렬 단계에서 입구가 E의 가까운 림
  5 mm 바깥, 림 위 75 mm에 오고, E는 손가락 끝 방향 정면에 온다.

**겪은 문제와 처리**
- **첫 transfer(run 20261206-223217 seed 0, 22:59)는 붓기 전에 끝났다.**
  - 그때 `lip_height`는 55 mm였다. 정렬에서 D 바닥이 E 림보다 15 mm 아래로 내려가자 저자가 E를 뺐다.
  - 저울이 −77.12 g 뛰어 컨트롤러가 abort했고, 기울이기 전이었다. → `lip_height` 75.
- **주둥이.**
  - 카메라는 tag 판만 보고 주둥이는 보지 못한다. 물은 손가락 끝 쪽으로 기울이고 D는 잡힌 그대로 들려 가므로,
    잡는 순간 주둥이가 손가락 끝 방향을 향해야 한다.
  - 이번 run은 저자가 중간에 D를 돌려 맞췄다.
  - 이제 `preview_plan.py --spout DEG`(저자가 읽은 주둥이 방향, base 기준)가 시드마다 다음을 출력한다.
    - 필요한 방향
    - 지금 방향과의 차이(15°를 넘으면 D를 돌릴 각도)
    - tag 판이 그리퍼 기준으로 어디에 오는지
  - run 231435에서 시드별로 필요한 주둥이 방향: s0 −92°, s1 −102°, s2 +78°, s3 +67°, s4 +59°, s5 +88°.
  - `--spout`는 아직 run에서 써 보지 않았다.
- **인식 relay race:** 위 4번. 코드는 고치지 않았다.

**기록**
- 노트북 `~/real_cell_runs/real_A_20261206/`:
  - `plan_transfer_w30*.{sh,log}`, `preview_transfer_w30*.txt`
  - `transfer_seed0_dry_run1.log`(첫 시도), `transfer_231435_seed0_dry.log`
  - `change_ag95_to_stir*.log`, `stir_E_1.log`, `stir_E_2_deeper.log`, `dock_stir_home.log`, `bringup_cell_2258.log`
- `~/real_cell_runs/stir/log.csv`, 계획 `~/real_cell_runs/20261206-231435/`
- PN64 bag: `~/bags/20261206_run231435_seed0_dry`, `20261206_change_ag95_to_stir`, `20261206_stir_E`, `20261206_stir_E_deeper`

**아직 아닌 것**
- 한 번뿐이고 사람 개입이 1회 있었다. 반복성은 아직 모른다.
- 붓는 동안의 입구 위치를 자로 재지 않았다. 영상으로 확인할 수 있다.
- run 드라이버(`run_NNN.json`)가 없다. 단계를 손으로 이었다.

## B, C 계획 (2026-12-07 해 볼 것)

B와 C는 A 앞에 AG-95 pick-place(`place_real`) 하나가 붙는다. 그다음은 A와 같다
(transfer → stir rod → stir → AG-95). `place_real`은 rci-pc 시뮬(`--assume`)에서만 확인됐고 실물 재생은 처음이다.

**배치** (blocking_rule.py: X가 D보다 +x이고 |Δy| < 0.13 m이면 D를 막는다. 경계에서 2 cm 이상 뗀다)

| case | D | E | O | 옮기는 것 |
|---|---|---|---|---|
| B | box 위 (지금 자리) | 팬 위 | 80×80×37 받침 위 (0.48, −0.30), 판 0°로 시작 | O → 받침 (0.50, 0.10) |
| C | box 위 | 받침 위 (0.48, −0.30), 판 **−135°**로 시작 | 받침 위 (0.50, 0.10) | E → 팬 (0.37, 0.31) |

시뮬 수율(판 검사 포함):
- B: 2/2, O의 판이 −29° / −19°로 끝난다.
- C: 계획 6/8, 판 통과 4/8. 놓인 E의 판은 −90° ± 30° 안이어야 한다.
- B 다음의 붓기: 2/2.

**한 run의 순서**
1. AG-95 장착: 두 툴 모두 거치대에 있으므로 `tool_change.py undock ag95 --home`부터.
2. 인식(relay 끔) → `plan_remote.sh --perceive --move beaker3 --place 0.50,0.10 ...`(B) 또는
   `--move beaker2 --place 0.37,0.31 ...`(C). 받침은 `--move`가 `--risers`로 넣는다.
3. 미리보기와 채점으로 시드를 고른다. 첫 회는 옮길 비커의 grasp-only 시험을 먼저 한다(오늘 D에서 한 것처럼).
4. place 재생(`sdl_trajectory_replay`, 붓기 없음, relay 불필요).
5. **다시 인식하고** transfer를 계획한다. 옮긴 비커의 실제 자리와 C의 E 림 높이를 새로 잰다.
   그다음은 A의 1–7과 같다.
- 계획이 두 번이라 run당 계획만 약 30분(시드 6개 기준 한 번 약 14분)이다.

**미리 정할 것**
- **받침 실물:** 80×80×37 받침이 두 개 필요하다(B: O의 시작 자리와 주차 자리, C: E의 시작 자리와 O 자리). 있는지 확인한다.
- **떠난 받침:** O(B)나 E(C)가 떠난 빈 받침은 다음 transfer 계획에 들어가지 않는다.
  `--risers`는 비커 밑에만 받침을 두고, 호출한 쪽의 `SDL_RISERS`를 덮어쓴다.
  방법은 둘이다. place 뒤에 빈 받침을 치우거나, `plan_remote.sh`가 호출한 쪽의 받침을 합치게 고친다.
- **D의 주둥이:** B/C에서도 D는 안 움직인 채로 붓기 때문에 A와 같은 문제다.
  - 인식 전에 주둥이를 대략 +y 쪽(+60…+90°)에 둔다. run 231435의 시드 6개 중 4개가 그 범위였다.
  - `--spout`로 15° 안의 시드를 고른다.
  - 판 마운트가 beaker1에 붙어 있으므로(판이 비커와 같이 돈다), 판과 주둥이 사이 각도를 한 번 재 두면
    인식한 판 방향에서 주둥이를 계산할 수 있다. 저자 확인이 필요하다.
