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
   - 2026-12-10 보드가 젖어서 다시 인쇄했고 **1.05배로 나왔다(태그 73.5 mm, 저자가 자로 잼)**. 같은 자리에 붙였다.
     형상은 `board_73p5mm.yaml`(static_cameras.py 기본값, `--board`), 검출은 `board_detect_73p5mm.yaml`.
     **비커 태그는 그대로 70 mm**(`three_beakers.yaml`). 다시 인쇄하면 반드시 자로 재서 두 파일의 크기를 같이 고친다.
     배율이 틀려도 재투영은 깨끗하게 나오므로 자로만 잡힌다.
2. PN64: `ros2 launch sdl_cell_bringup perception_nuc.launch.py objects_config:=$HOME/sdl_ws/src/sdl_project/ros2_cell_ws/src/sdl_cell_bringup/config/real/board_detect_73p5mm.yaml wrist:=false side_2_profile:=1280x720x30`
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

## Case A 체인 실기 (2026-12-07, `run_chain.py`)

`run_chain.py`는 transfer → `change ag95 stir_rod` → stir → `change stir_rod ag95`를 한 번에 잇고, 처음 실패한 단계에서 멈춘다.
결과는 `run_NNN.json`에 남는다. 실행 직전에는 매번 저자에게 묻는다.

| run | 계획·시드 | 결과 |
|---|---|---|
| 1 (13:46) | 20261207-132008 s5 (팔꿈치 뒤집힌 계열) | 붓기 중단, E 1.26 g. 40°에서 j1이 상한에 닿았다. 복귀하며 손목이 1.2초 만에 203 mm 내려앉았다 |
| 2 (15:20) | 20261207-145327 s4 (compact) | 붓기 목표 거부: 저울이 −0.21 g이었다(`container_grams must be zero or positive`). 붓기 없이 D를 되돌렸다 |
| 3 (15:25) | 같은 s4, D가 계획에서 x로 −9.8 mm 어긋남(저자: 그냥 실행) | 잡기는 됐다. 13.93 g에서 멈춰 16.20 g이 들어갔다(목표 30 g). 복귀는 정상 경로, TCP 64 mm/s 이하 |
| 4 (16:08) | 20261207-154854 s0 (compact, 주둥이 −92°, preview 66°에서 j6) | 붓기 29.95 g / 46.2 s / 최대 51.5°, tail 0.89 g. D를 되돌리고 50 mm 물러났다. 마지막 `Go_Home_MoveIt_Final`이 INVALID_MOTION_PLAN으로 거부됐다(아래). 손으로 home에 보낸 뒤 `--start tool_to_rod`로 이었다: 공구 교환 50.1 s, stir 46.2 s(저울 30.16 → 30.16 g), 복귀 교환 55.3 s, 모두 ok |

**run 4의 home 실패**
- MoveIt이 시작 자세를 충돌로 봤다: `floor`와 `gripper_base_link`.
  - MoveIt의 AG-95 모델은 실제와 90° 돌아가 있다. 그래서 낮은 자세에서 모델의 그리퍼 몸통이 바닥 상자에 들어간다.
  - 실제 그리퍼는 바닥에 닿지 않았다. 손목 높이 0.146 m였다.
- 복구 순서 (매번 저자에게 묻고 움직였다):
  1. `tool_change.py line --by 0,0,0.12`: 자세는 그대로 두고 손목을 12 cm 수직으로 올렸다(9.4 s). `/check_state_validity`로는 4 cm만 올라가도 충돌이 아니다.
  2. `tool_change.py home`: MoveIt으로 rack home에 갔다.
  3. `run_chain.py … --start tool_to_rod --out chain_4_cont`.
- **고친 것 (12-07, bringup_5부터):**
  - `fr5_stage1.config.yaml`의 `tool_changer.gripper_yaw_deg: 90`을 추가했다. bringup이 이 값을 MoveIt과 robot_description에 넘긴다.
    - 흐름은 cho_robot_project의 `launch_utils.tool_changer()` → xacro 인자 `tool_changer_gripper_yaw_deg` → `fr5_ag95_gripper yaw`이다.
    - MoveIt의 `tool_changer` 인자는 `LENGTH,RADIUS,CAMERA_DEG,YAW`이고, 카메라가 없으면 비워 둔다(`0.103,0.09,,90.0`).
    - yaw가 0이면 설명이 이전과 같다. FR5 launch golden 34건이 그대로 통과한다.
  - run 4가 멈춘 자세에서 계산한 그리퍼 모델의 최저점은 다음과 같다.
    - yaw 0: jaw box가 z −0.003으로 바닥 위면(0)보다 낮다.
    - yaw 90: changer 원통이 z +0.024로 가장 낮다.
  - 재시작한 MoveIt의 `/check_state_validity` 결과:
    - run 4의 끝 자세, rack home, 랙의 approach·exit 끝, stir 위 자세는 모두 valid다.
    - `stir_rod docked`만 floor 충돌로 나온다. MoveIt이 rod를 달아도 AG-95를 모델링하기 때문이며, 이 자세는 MoveIt이 아니라 직선 구간으로 간다.
- **남은 위험:**
  - 계획 안의 일부 행은 여전히 MoveIt이 충돌로 본다(20261207-154854 s0의 Pick 41–75행, s1 824–875행). replay는 JTC로 가므로 실행에는 상관없다.
    - 다만 그 구간에서 중단되면 중단 경로의 MoveIt home이 다시 거부될 수 있다.
  - changer 원통의 반지름 0.09는 측정값이 아닌 자리표시값이다. Magbot·어댑터의 실제 최대 반지름을 재면 여유가 늘어난다.
  - s0만 계획이 home으로 돌아가는 구간 없이 후퇴에서 끝났다. 그래서 트리의 마지막 MoveIt home이 낮은 자세에서 시작했다.

**run 4의 stir**
- dry-run(16:18)은 E의 바닥을 (0.3618, 0.3213, 0.0929)로 봤다. 계획의 rim (0.3619, 0.3214, 0.1625)과 맞는다.
- 실제 stir(16:20)는 (0.3546, 0.3139, 0.0987)을 썼다. xy로 10.3 mm, z로 +5.8 mm 다르다. E의 9 mm 흔들림과 같은 크기다.
- 맞는 값이 dry-run 쪽이라면, rod 끝은 바닥 11 mm 위에서 E의 중심에서 10 mm 벗어나 돌았다. 벽에 닿지는 않았다(저울 +0.00 g). 그래도 계획한 여유보다 좁다.
- stir 직전에 E의 위치를 몇 초 평균하거나 계획 값과 비교하면 이 위험을 줄일 수 있다.
- **고친 것 (저자 12-07: 인식한 z 대신 정해진 높이로, run 4보다 2 cm 아래):**
  - `stir.py --tip-z Z`: rod 끝이 원을 도는 높이를 base_link z로 고정하고, 인식은 xy만 쓴다. 들어가는 높이는 바닥이 `Z − depth`에 있다고 보고 잡는다.
    - 인식한 바닥이 그 값에서 `--max-z-gap`(0.035 m) 넘게 떨어져 있으면 거부한다. 예를 들어 E가 riser 위로 옮겨졌을 때다.
  - 실기 결과 (16:43–16:55, 매번 공구 교환 → stir → 교환 복귀):
    - tip z 0.0837 (run 4보다 20 mm 아래): rod가 저울을 살짝 눌렀다(저자가 봄). 그때 stir.py는 저울을 시작 전·끝난 뒤에만 읽어서(0.00 → 0.00 g) 눌림을 잡지 못했다.
    - tip z 0.0887 (5 mm 위): 저자 OK, "stir는 이렇게 하는 걸로". rod가 E 안에 있는 동안 저울 183회(5 Hz) 모두 +0.00 g.
  - **`run_chain.py --tip-z`의 기본값은 0.0887이다.** 음수를 주면 예전처럼 인식한 바닥 + depth로 간다.
  - `stir.py`는 이제 rod가 E 안에 있는 동안의 저울 최대 변화도 남긴다. `--scale-tolerance`(0.5 g)를 넘으면 `PRESSED`로 표시한다.
  - E의 xy는 이제 첫 pose 하나가 아니라 2초 동안 받은 pose의 중앙값이다.
    - E는 5–8 mm 떨어진 두 값 사이를 오간다. 예: (0.371, 0.308)과 (0.365, 0.303). 한쪽이 몇 초씩 이어져서 중앙값도 다른 쪽을 고를 때가 있다.
    - run마다 y가 0.303–0.325로 달랐다. 벽에 닿지는 않았다.
- **bringup_5의 컨트롤러 누락:** 재시작 때 spawner가 `joint_space_position_controller` 활성화에서 10초 시간 초과로 두 번 실패하고 죽었다. 그래서 `gripper_controller`와 `tool_io_controller`가 올라오지 않았다.
  - 저자의 짐작은 선을 뽑았다 다시 꽂은 탓이다.
  - 공구 교환이 AG-95 도킹 자세에서 release 펄스를 못 보내고 멈췄다. 팔은 안전했다.
  - 복구: bringup_6으로 재시작하자 네 컨트롤러가 모두 active가 됐다. 그 뒤 `tool_change.py release`, `leg ag95 approach 1 out`, `leg ag95 approach 2 out`, `undock stir_rod --home`, `run_chain.py --start stir` 순으로 이었다.
  - **bringup을 다시 켠 뒤에는 `ros2 control list_controllers`에서 `gripper_controller`와 `tool_io_controller`가 active인지 먼저 본다.**

**run 1 뒤 고친 것** (커밋 안 함, bringup_4부터 적용)
- `pouring_controller.cpp`:
  - 들어가던 단계에서 실패하면 그 단계를 거꾸로 되짚는다: Pouring→Untilt, Align→Unalign, Level→Unlevel.
  - 되짚기마저 실패할 때만 관절 공간 Return으로 간다.
  - Return은 모든 관절을 하나의 minimum-jerk 프로파일로 움직인다. 상한은 `return_joint_speed` 0.15 rad/s, `return_joint_accel` 0.3 rad/s².
  - run 1의 시작·끝 관절에 대 보면 9.5초에 최고 46 mm/s다. 이전에는 1.2초에 750–860 mm/s였다.
- `preview_plan.py`: 계획의 handover 자세에서 컨트롤러처럼 입구를 축으로 기울여 본다.
  - 관절 한계에 먼저 닿으면 `<-- SHORT`로 표시한다.
  - run 1의 s5를 41°로 예측했다(실제 40°).
  - 팔꿈치 뒤집힌 계열(주둥이 +55…+124°)은 33–47°에서 j1에 걸린다. compact 계열(주둥이 −77…−104°)은 69°까지 기울인다.
  - **SHORT 시드는 쓰지 않는다.**

**run 3의 붓기**
- 멈출 때 컨트롤러는 아직 떨어지는 중인 물을 22.59 g으로 예측했다. 실제로 더 들어온 것은 2.27 g이었다.
- 물은 한 번 멈추면 다시 붓지 않는다(trim 없음). 그래서 16.20 g에서 끝났다.
- 12-06의 30.29 g은 50초 동안 천천히 부었고, 예측은 1.27 g이었다.
- D를 더 채워서 처음에 한꺼번에 쏟아졌을 가능성이 크다. D의 물 높이를 기록하자.

**인식에서 겪은 것**
- O(beaker3)가 14 mm 흔들렸다.
  - home의 손목 카메라가 O의 tag를 문턱(margin 35) 근처에서 읽다 말다 했고, 읽을 때마다 side_2 값을 덮어썼다.
  - 저자가 O를 반시계로 20° 돌려 해결했다(판 −95° → −61°).
- E(beaker2)는 자주 9 mm 흔들렸다.
  - side_2에서 tag가 36 px로 작고, side_1은 TF extrapolation으로 이따금 빠진다.
  - 손목 복구로 찾은 E는 바닥 높이가 0.080으로 저울 판(0.092)보다 낮았다. 손목 카메라의 z는 약 12 mm 낮게 본다.
- 손목 복구는 한 번 팔이 움직이기 전에 거부됐다. 그 순간 PN64의 카메라 상태가 2–5초 끊겨 모두 `stale`이었다.
- 매 붓기 전에 저울을 손으로 0으로 맞춘다. RS232로는 tare할 수 없다.

**기록** `~/real_cell_runs/real_A_20261207/`: `chain_{1,2,3,4}/`, `chain_4_cont/`, `chain_*.console.log`, `bringup_{3,4,5,6}.log`, `stir_tipz0837/`, `stir_tipz0887/`, `plan_transfer_w30_*.log`, `preview_w30_{5,7}.txt`.
PN64 bag: `~/bags/20261207_chainA_seed5`, `20261207_chainA_run2_seed4`, `20261207_chainA_run3_seed4`, `20261207_chainA_run4_seed0` (run 4 전체: 붓기, 손 복구, 공구 교환, stir, 복귀), `20261207_stir_tipz0837`, `20261207_stir_tipz0887`.

## B, C 받침 배치와 실기 순서 (2026-12-07 저녁 시뮬로 정함)

B와 C는 A 앞에 AG-95 pick-place(`place_real`) 하나가 붙는다. 그다음은 A와 같다(transfer → stir rod → stir → AG-95).
- 옮기기도 옆에서 잡는다(저자 12-07 17:01 "옆 잡기로 B 진행하자"). 이전 판의 "위에서 잡아"는 적용하지 않는다.
- 아래 수치는 모두 rci-pc 시뮬(`--assume`, 로봇 안 움직임)이다. 실물 재생은 아직 없다.
- 장면은 오늘 실기 그대로다: AG-95 0.103 / yaw 90 / standoff 0.010, 저울 팬 (0.37, 0.31), 두 rack.
- 측면 카메라 side_2의 스탠드는 상자 하나로 넣었다(`rack_cam2`, 위치는 근사).
- 파일: `~/real_cell_runs/sweep_20261207_bc/`. `env_stand_dA.sh`가 장면이고, `summarize.py`가 CSV를 조건별로 센다.

**배치 (추천)** — 받침 두 개, B와 C가 같은 자리를 쓴다.

| | 자리 (base_link, m) | B | C |
|---|---|---|---|
| D (beaker1) | box 위 **(0.347, −0.303)**, 판 **−179°** (case A run 4 그대로) | 그대로 | 그대로 |
| 받침 PA | **(0.50, −0.26)** | O가 여기서 시작, 판 **약 30°** (15–30° 됨) | E가 여기서 시작, 판 **약 −60°** |
| 받침 S | **(0.62, 0.10)** | 비어 있다. O를 여기로 옮긴다 | O가 서 있다, 판 −60° |
| 저울 팬 | (0.37, 0.31) | E, 판 −88° | 비어 있다. E를 **(0.37, 0.335)**에 놓는다 |

- PA는 blocking_rule로 D를 막는 자리다(|Δy| 0.043 m). S는 막지 않는다.
- **D를 box의 −x 끝(오늘 17:30 자리, 판 +91°)에 두지 않는다.**
  - O가 이제 box에 올라가지 않으므로 case A 자리로 돌려놓는다.
  - −x 끝에서는 B 다음 붓기의 쓸 수 있는 compact 시드가 0/10이었다. compact 계획은 나왔지만 모두 lip 검사에서 거절됐다.
  - case A 자리에서는 4/10이었다. O가 S 또는 (0.65, 0.00)에 있을 때다.
  - 왜 다른지는 따로 가려 보지 않았다. 자리와 판 방향이 같이 바뀌었다.
- S의 차선은 (0.65, 0.00)이다. 옮기기 수율은 같았고, 그 뒤 붓기의 compact 시드가 더 적었다(아래 표).
- A를 돌릴 때도 받침 두 개는 그 자리에 두고 `--support`로 알려 준다. O는 S 위에 둘 수 있다.

**시뮬 결과** (D는 case A 자리, 스탠드 포함; Wilson 95 %)

| 단계 | 조건 | 계획 | 쓸 수 있는 것 |
|---|---|---|---|
| B 옮기기 | O: PA(판 30°) → S, 예산 150 s | 3/4 | 3/4 (0.30–0.95) |
| B 옮기기 | O: PA → (0.65, 0.00), 판 30°·15° | 3/4 | 3/4 (0.30–0.95) |
| B 다음 붓기 | O는 S 위, E 팬 | 4/4 | compact 2/4 (0.15–0.85), 기울기 67°·61° |
| B 다음 붓기 | O는 (0.65, 0.00) | 6/6 | compact 2/6 (0.10–0.70), 69°·61° |
| C 옮기기 | E: PA(판 −60°) → 팬 **(0.37, 0.335)**, O는 S, 예산 90 s | 4/4 | 판 ±30°: 3/4 (0.30–0.95); ±40°: 4/4 (0.51–1.00) |
| C 옮기기 | 같은 것, 팬 (0.37, 0.345) | 4/4 | 판 ±30°: 1/4 (0.05–0.70); ±40°: 3/4 (0.30–0.95) |
| C 옮기기 | 팬 (0.37, 0.345), O는 (0.65, 0.00) | 4/6 | 2/6 (0.10–0.70) |
| C 옮기기 | 팬 가운데 (0.37, 0.32)에 놓기, 예산 90 s | 0/4 | (0.00–0.49) |
| C 다음 붓기 | O는 S, E는 (0.37, 0.335) | 4/4 | compact 2/4 (0.15–0.85), 54°·56° |
| C 다음 붓기 | O는 S, E는 (0.37, 0.345) | 4/4 | compact 2/4 (0.15–0.85), 65°·54° |
| C 다음 붓기 | O는 (0.65, 0.00) | 8/8 | compact 1/8 (0.02–0.47), 55° |

- "쓸 수 있는 것"의 정의:
  - 옮기기: 채점기 ACCEPT. 판 검사를 포함한다.
  - 붓기: ACCEPT이면서 compact 계열인 것. posture에 j3 +2.6 rad 이상이 없는 것이 compact다.
- 기울기는 `preview_plan.py --full`이 계산한, 입구를 축으로 기울일 수 있는 최대치다(max_tilt 69°).
- 비교: case A run 4의 compact는 6개 중 3개였고, 기울기는 66°·69°·58°였다. 실제로 30 g을 부은 s0은 66°였다(SHORT 표시).
- 시드 수가 적다. 두 S 자리의 차이는 통계적으로 유의하지 않다.
- B의 판 범위는 PA → (0.38, 0.06)으로 쟀다(D는 −x 끝).
  - 15°: 2/2. 30°: 6/6(±10 mm 어긋난 것 포함). 45°: 0/2. 60°: 0/6.
  - 45° 이상에서는 판이 +y 집기 통로에 들어가 접근 IK가 실패한다.

**안 되는 배치와 이유**
- **O를 D의 상자 위(D 앞)에 두면 B 계획이 나오지 않는다.**
  - 시드 14개 중 0개다(0.00–0.22). 4개 자리에서, 180 s 예산까지 넣었다.
  - 플래너가 찾은 접근은 +32° 하나뿐이고, 팔을 거의 다 뻗는다. 집기 IK는 0–9/1024다.
- **(0.48, −0.30)**(12-06 자리)에서는 −y에서 집는다. 그리퍼가 side_2 스탠드에 닿는다(preview AG-95 몸통 −4 / −49 mm).
- **O를 (0.38, 0.06)에 놓으면 옮기기는 되지만(10/10), 그다음 붓기에 compact 시드가 없다.**
  - 0/4이고, 모두 팔꿈치가 뒤집힌 계열이다. 이 계열은 j1 한계에 걸려 28–45°까지만 기울인다.
  - O가 compact 계열의 손목 자리(case A run 4 s0: wrist3 (0.357, 0.074))에 선다.
- **O를 (0.555, 0.04)·(0.50, 0.10)에 놓으려 하면 집지 못한다.** 비어 있는 그 받침이 PA의 +y 집기 통로 아래에 있다.
- **C에서 O가 (0.38, 0.06)에 서 있으면 E를 집지 못한다**(0/14, 팬 자리 세 곳, 예산 150 s 포함).
  실패하는 곳은 팬에 놓기가 아니라 PA에서 집기(IK 0/1024)다.
- **C에서 E의 판을 30°로 시작하면 팬 위에서 +26°로 끝난다.**
  - 집기와 놓기가 모두 +y에서 와서, E가 −4…+9°만 돈다.
  - 12-06 저자 규칙(팬 위 판 −90° ± 30°)에 걸린다. 그래서 −60°에서 시작한다.
  - 판을 더 돌릴 여유가 없다. 판 모서리와 스탠드 상자(근사) 사이가 −60°에서 5 mm, −65°에서 2 mm, −70…−80°에서 0 mm다.
- **B에서 D를 box −x 끝에 두면 (0.65, 0.00)으로 옮기는 계획이 0/2였다.**
  O가 옮기는 중에 9–12° 기울어 5° 직립 한도에 걸렸다. D를 case A 자리로 옮기고 예산을 주니 2/2가 됐다.

**저자 결정 필요**
1. **side_2 스탠드를 플래너에 넣을지.** 12-06에 저자가 장애물에서 뺐다. 위 결과는 모두 넣은 것이다(추천).
   - 넣으려면 실기 `plan_remote.sh` 앞에 `SDL_RACK_BOXES`를 세 상자로 준다:
     `rack_ag95:0.6985,0.3141,0.1285,0.181,0.106,0.283;rack_stir:0.6725,-0.3391,0.0985,0.127,0.090,0.223;rack_cam2:0.505,-0.455,0.2585,0.080,0.070,0.543`
   - 넣지 않으면 `preview_plan.py --full`의 "AG-95 body" 줄로 시드를 거른다(case A run 4는 +144 mm였다).
2. **C의 팬 판 허용폭 (12-06 저자 규칙 −90° ± 30°).**
   - E는 −60°에서 시작해 팬 위에서 −51…−79°로 끝났다.
   - (0.37, 0.335)에서는 4개 중 1개(−56°)가 경계에서 거절됐다. (0.37, 0.345)에서는 3개(−51°, −57°, +14°)가 거절됐다.
   - cam_vis로는 팬 위 −51°도 두 옆 카메라가 모두 읽는다(side_1 −105…−45°).
   - 허용폭 40°로 다시 채점하면 (0.37, 0.345)의 run 20261207-223055에서 3/4가 통과한다.
     - 계획할 때 `SDL_SCORE_PLATE_TOL=40`을 앞에 주면 채점기에 `--plate-tol 40`이 간다(12-07 밤 추가; run 20261207-234159에서 −60° 판이 ACCEPT됐다).
     - 이미 끝난 run은 rci-pc에서 다시 채점한다:
       `ssh rci-pc "cd ~/sdl_ws/src/sdl_project && python3 scripts/real_cell/score_real_trajectories.py ~/real_cell_runs/RUN --posture-warn --plate-tol 40"`
       이 명령은 출력만 한다. deliver로 내보내려면 `--export`를 붙이고, 노트북의 run 폴더로 deliver를 다시 가져온다.
3. **C에서 E를 놓는 자리는 팬 중심에서 +y로 25 mm 간 (0.37, 0.335)다.**
   - 비커가 팬 가장자리에서 13 mm 안쪽이다(팬 130 mm 기준).
   - 팬 가운데 쪽 (0.37, 0.32)은 계획이 안 나온다(0/4, 예산 90 s).
   - (0.37, 0.345)는 계획은 나오지만 가장자리에서 3 mm 안쪽이고, 판 통과가 1/4였다.
4. **판을 옆 카메라가 못 읽는 경우.** cam_vis 모델 기준이며, 실물에서는 다를 수 있다.
   - C에서 PA 위 E의 판 −60°는 옆 카메라가 못 읽는다. 손목 카메라로 잰다(아래).
   - B 뒤 S 위 O의 판(+87…+98°)은 side_1이 읽는다.
5. **붓기 기울기.**
   - compact 시드 기울기는 B 뒤 61–67°, C 뒤 54–56°다. case A run 4의 s0은 66°에서 30 g을 다 부었다.
   - 이보다 낮은 시드가 30 g을 다 부을지는 확인하지 않았다. 물이 많을수록 덜 기울여도 된다.
   - preview 기울기가 높은 시드를 고른다.

**받침 놓기** (팔이 움직이는 줄은 매번 직전에 저자에게 묻는다)
1. AG-95를 단 채 `tool_change.py home`으로 rack home에 간다.
2. `scripts/real_cell/point_at.py 0.50,-0.26 0.62,0.10 --from-home`이 자리마다 `tool_change.py line --by …` 줄을 출력한다.
   - PA: 옆으로 240 mm(`0.1998,-0.1324,0`) 간 다음 125 mm씩 두 번 내려간다.
   - S: 옆으로 196 mm씩 두 번(`0.1599,0.1138,0`) 간 다음 두 번 내려간다.
   - 조 끝이 받침 윗면 20 mm 위에 온다. 돌아오는 줄도 함께 출력한다(위로 간 다음 옆으로).
3. 조 끝 아래에 받침을 밀어 넣는다. 윗면 십자 홈이 조 끝 바로 아래에 오게 한다. 옆면은 벤치 x, y축에 나란하게 둔다(플래너는 축에 나란한 상자로 본다).
4. 받침 옆면 홈에 맞춰 벤치에 테이프를 붙인다. 다음 run부터는 테이프에 맞춘다.
5. 돌아오는 줄로 home에 간다.
- 받침은 인식되지 않는다. 자리가 틀리면 계획이 틀린다.

**비커 놓기와 확인** (팔 안 움직임)
- D를 box 위 (0.347, −0.303)에 두고 판을 −x(−179°)로 돌린다. case A run 4처럼 둔다.
- B: O는 PA(판 약 30°), E는 팬(판 −90° 근처), S는 비운다.
- C: E는 PA(판 약 −60°), O는 S(판 −60°), 팬은 비운다.
- 확인 (B):
  `layout_check.py --support pa=0.50,-0.26 --support s=0.62,0.10 --expect beaker1=box --expect beaker3=pa --expect beaker2=pan`
  C는 `--expect beaker2=pa --expect beaker3=s`다.
  - 모든 비커가 `on …`이고 `under the 5 mm margin`이 없어야 한다. blocking rule이 B(또는 C)로 나와야 한다.
  - 옆 카메라가 판을 못 읽는 비커(C의 E)는 `no pose`로 나온다. 그때는 손목 카메라로 잰다.

**손목 카메라로 재기** (팔이 움직인다 — 매번 저자에게 묻는다)
- `scripts/real_cell/look_at.py survey_r2c0`: 공구 축이 (0.483, −0.326)에 닿는다. PA 옆이다. 실물에서는 아직 안 써 봤다.
- 12-07에 box를 읽은 자리는 `survey_r5c0`이다.
- 멈춘 채로 `measure_vessels.py beaker1 beaker2 beaker3 --camera wrist --min-margin 55`를 돌린다. 그다음 `tool_change.py home`으로 돌아온다.
- 손목 복구 sweep(`--recover`)은 PN64의 TF 지연으로 tag를 놓친다(12-07). 멈춰서 읽는다.
- pose node는 비커가 움직이지 않는 동안 마지막 pose를 HELD로 유지한다(`plan_remote.sh`의 `--recover` 설명).
  - 그래서 home으로 돌아온 뒤에도 `--perceive`가 그 값을 쓸 수 있어야 한다. 첫 회에 확인한다.
  - 못 쓰면 `--perceive`가 occlusion recovery sweep을 시작하려 한다. 팔이 움직이므로 저자에게 먼저 묻는다.

**계획과 재생**
- 래퍼: `~/real_cell_runs/real_BC_prep/`.
  - `plan_B_place.sh`, `plan_C_place.sh`, `plan_BC_transfer.sh`가 아래 1과 4의 명령을 `env_bc.sh`의 장면으로 돌린다.
  - 장면은 case A의 `plan_transfer_w30.sh`와 같고, 스탠드 상자가 더해졌다. `STAND=0`이면 스탠드 상자를 뺀다.
  - 모두 `--no-recover`다. 옆 카메라가 못 보는 비커가 있으면 sweep을 돌지 않고 멈춘다.
  - 계획만 하고, 팔은 움직이지 않는다.
1. place 계획 (B):
   `PLAN_BUDGET_S=150 plan_remote.sh --perceive --move beaker3 --place 0.62,0.10 --support 0.50,-0.26 --support 0.62,0.10 --pan 0.37,0.31 --posture-warn 0 1 2 3`
   - C는 `--move beaker2 --place 0.37,0.335`다. 받침 두 개는 같다.
   - `--support`에는 셀에 있는 받침을 **모두** 준다. 비커가 없는 받침도 장애물(`riser_emptyN`)이 된다.
   - 비커가 받침 모서리에 걸치면 거절된다.
   - `PLAN_BUDGET_S`는 3번 시도 대신 예산까지 다시 계획한다. PLAN_TIMEOUT(300 s)보다 작게 준다.
2. `preview_plan.py --full`로 시드를 고른다. "AG-95 body" 줄과 카메라 박스 줄이 모두 여유가 있어야 한다.
3. place 재생(`sdl_trajectory_replay`). 붓기가 없으므로 relay는 필요 없다. 재생 전에 저자에게 묻는다.
4. **다시 인식하고** transfer를 계획한다.
   `plan_remote.sh --perceive --from beaker1 --to beaker2 --support 0.50,-0.26 --support 0.62,0.10 --pan 0.37,0.31 --material liquid --grams 30 --posture-warn 0 1 2 3 4 5`
   - PA는 이제 비어 있지만 `--support`로 계속 넣는다.
   - compact 시드만 쓴다(posture에 j3 +2.6 이상이 없는 것). preview 기울기가 높은 것을 고른다.
   - D의 주둥이는 case A와 같이 다룬다(위 "Case A 첫 실기"의 "주둥이").
     이 시뮬의 compact 시드는 주둥이 −76…−111°를 요구했다. `preview_plan.py --spout DEG`로 15° 안의 시드를 고른다.
5. 그다음은 A와 같다: `check_replay.py --write-params` → `run_chain.py`.

**아직 안 한 것**
- 실물 재생은 B, C 모두 없다. 첫 회는 옮길 비커의 grasp-only 시험부터 한다(12-06 D처럼).
- 스탠드 상자, 받침 자리, 손목 survey 자리는 모두 근사다. 첫 회에 preview 여유와 손목 측정을 실물로 확인한다.

## 시나리오 A·B·C 반복 실기 (2026-12-09 준비)

저자 목표(12-08): "10g, 30, 50g해서 5번 or 10번씩 해서 실험하고 그 과정을 잘 녹화해놓고 분석". 매 run은 체인 전체다("Whole chain each run").

### 한 run

| 경우 (`--case`) | 순서 |
|---|---|
| C가 A의 +x 통로 안 (`c_blocks_a`) | rearrange (C → stir 자리, 12-09 저녁부터 (0.45, 0.05) 47 mm, `rearrange.py`) → transfer (A→B, G g) → transfer2 (B→C 전부) → tool_to_rod → stir C → tool_to_ag95 |
| C가 통로 밖 (`c_clear`) | transfer → to_stir_spot (C → stir 자리) → transfer2 → tool_to_rod → stir C → tool_to_ag95 |

`run_chain.py`(12-09 0시 고침, 커밋 안 함)가 하는 일:
- **순서:** C move 계획의 REQUEST.env 위치에 `blocking_rule`을 적용해 정하고, 그 결과를 run의 decision으로 남긴다(`--move-at auto`).
- **held_vessel_relay:** 각 transfer 직전에 source를 들어 올리는 비커로 바꾼다(A, 그다음 B).
- **저울:** 각 transfer 앞뒤로 1.5초 평균을 남긴다.
  - B는 처음부터 끝까지 판 위에 있다.
  - transfer2 뒤 값에서 첫 transfer 앞 값(빈 B)을 빼면 B에 남은 양이다(`pour2.kept_in_b_g`).
- **첫 동작 전 거부 (무시할 수 없다):** 아래에 해당하는 계획이면 팔이 움직이기 전에 멈춘다.
  - `--assume` 위치로 만든 계획(plan_remote도 이런 계획은 replay하지 않는다).
  - REQUEST.env가 없는 계획.
  - 역할이 다른 계획. 예를 들어 transfer 자리에 B→C 계획을 넣은 경우다.
- **첫 동작 전 계획 대조:** 아래 중 하나라도 맞지 않으면 팔이 움직이기 전에 멈춘다(`--no-layout-check`로 무시).
  - 각 transfer 계획의 C 위치가, 체인이 C를 놓을 자리와 20 mm 안에서 맞는지.
  - A·B 위치가 계획들 사이에서 맞는지.
  - 모든 계획에 37 mm 받침 두 개(C 시작 자리, stir 자리)가 있는지.
    - C가 옮겨 간 뒤 시작 자리 받침은 빈 채로 남는다.
    - 12-08 시뮬 계획(233147, 232120)에는 이 빈 받침이 없었다. 계획마다 `--support`로 둘 다 준다.
- **실패:** 처음 실패한 단계에서 멈춘다.
  - 같은 `--out --run`으로 다시 부르면 아직 안 된 첫 단계부터 잇는다.
  - 실패 기록은 남고, 그 run은 completed가 아니다.
  - 단계 로그는 덮어쓰지 않고 `<step>.2.log`로 남는다.
  - Ctrl-C나 예외로 끊긴 단계도 실패로 기록된다.
  - 이어 부를 때 `--receiver2` 등을 빼도 된다. run 기록의 역할, 순서, 계획을 그대로 쓴다. 다른 move 계획이나 다른 역할을 주면 거부한다.
  - `--start`로 아직 안 한 C move를 건너뛰면 멈춘다. 계획은 C가 이미 옮겨졌다고 가정하기 때문이다.
- **나눠 실행:** `--stop-after STEP`으로 체인을 나눠 부를 수 있다. 사이에 다시 인식하고 다음 계획을 세운다(`--help` 참고).

가짜 ROS(`ros2`, `tool_change.py`, `stir.py`를 흉내 낸 스크립트)로 점검했다. 로봇에는 연결하지 않았다.
- 정상 흐름: 막는 경우, 안 막는 경우, 두 번에 나눈 실행, case A의 기존 두 흐름.
- 거부와 기록: 계획이 어긋난 경우의 거부, stir 실패 뒤 잇기, 끊긴 단계.
- 따로 맡긴 코드 리뷰가 찾은 버그 5개를 고친 뒤 다시 확인했다: C 위치 대조 누락, 역할 대조 누락, 이어 부를 때 시나리오를 잃음, chain 뒤에 move가 붙음, 끊긴 단계가 기록되지 않음.
- 저울 읽기는 따로 띄운 ROS domain에서 가짜 `/scale/reading`으로 확인했다.

### 아침에 저자가 정할 것

1. **pour-all 컨트롤러를 live install에 빌드할지**
   - 지금 bringup_18은 예전 컨트롤러라 MODE_ALL이 없다. 빌드하고 bringup을 다시 켜야 transfer2를 할 수 있다.
   - 대상: sdl_cell_interfaces(Pour.action), sdl_pour_controller, sdl_cell_tasks, sdl_cell_bringup.
   - 12-08 scratch 빌드에서 테스트는 통과했다(C++ 89, Python 102+18).
   - drain 값(tilt_rate 0.1, end_tilt 1.75, hold 3 s, return 0.2)은 실물로 맞추지 않은 시작값이다.
2. **계획을 run마다 새로 할지, 고정 배치로 재사용할지**
   - 12-08 시뮬 시간(시드 4개, Isaac 시작과 채점 포함): A→B 10.4분, B→C 10.0분, C move 7.2분. 시드 1개일 때 시간은 재지 않았다.
   - **run마다 계획:** 계획 3개에 약 28분, 그리고 실행. 10·30·50 g × 5회 = 15 run이면 계획만 약 7시간이다.
   - **재사용:**
     - C 시작 자리를 두 곳 정한다. 하나는 A의 통로 안, 하나는 밖이다.
     - 아침에 각 상태를 실제로 인식해 계획 6개를 만든다(C move 2, A→B 2, B→C 2). 약 1시간이다.
     - 막는 경우의 A→B와 B→C는 C를 손으로 stir 자리에 둔 상태에서 인식한다.
     - 그 뒤 run마다 비커를 표시 자리에 되돌리고 `layout_check.py`로 확인한 뒤 체인만 돌린다.
     - 붓기 컨트롤러는 매번 태그로 인식한 rim과 손에 든 비커를 쓴다.
   - **제안: 재사용.** 같은 배치에서 반복해야 g별 붓기 결과를 비교할 수 있고, 하루 안에 끝난다. 그 대신 계획 성공률은 이 run들이 아니라 시뮬 sweep에서 와야 한다.
3. **C의 stir 높이 `--tip-z`** (`run_chain.py`는 A·B·C에서 기본값 없이 요구한다)
   - 계산값은 0.0337이다.
     - C 바닥 = 테이블 −0.013 + 받침 0.037 = 0.024.
     - 12-07의 0.0887도 pan 윗면(0.079)에서 9.7 mm 위였다. 같은 간격을 C 바닥에 더했다.
   - C 밑에는 저울이 없어서 rod가 바닥을 눌러도 잡지 못한다. `stir.py`의 PRESSED 판정은 판 위의 B를 읽는다.
   - **제안:** 먼저 `stir.py --vessel beaker3 --rod-length 0.350 --depth 0.005 --tip-z 0.0387 --dry-run`으로 본다. 첫 run은 0.0387(+5 mm)로 저자가 지켜보고, 괜찮으면 0.0337로 내린다.

### 하루 준비 (한 번)

1. bringup, 저울, PN64 인식은 위 "Case A 첫 실기" 준비와 같다. bringup을 다시 켰으면 `ros2 control list_controllers`에서 `gripper_controller`, `tool_io_controller`가 active인지 본다.
   - 12-09 0시에 scale_node와 scale_relay는 떠 있었지만 `/scale/reading`에 메시지가 없었다. 저울을 켜고 `ros2 topic echo --once /scale/reading`으로 확인한다.
   - 같은 시각 PN64는 ssh에 응답하지 않았다.
2. 받침 두 개를 `point_at.py`로 놓는다: stir 자리 (0.6, 0.0)와 C 시작 자리(`S0`). 둘 다 80×80×37이다.
3. 계획 환경: `source ~/real_cell_runs/abc_20261209/env_nocams.sh`
   - 랙 2개(AG-95, stir), AG-95 0.103 / yaw 90 / standoff 0.010, D 상자 (0.334, −0.300) 160×80×37.
   - 12-09 저자: 지금은 wrist 카메라로만 인식하고, 실기 때는 side_1/side_2를 팔에 방해 안 되게 위에 단다.
     그래서 측면 카메라와 스탠드는 충돌에서 뺐다(플래너 `rack_cam*` 없음; `preview_plan`/`rearrange`는
     `SDL_SIDE_CAMS_COLLIDE=1`일 때만 넣는다). 카메라를 새 자리에 달고 다시 보정하면 다시 켠다.
   - 인식: `wrist_survey.sh`로 A, B, C를 잰 파일을 `plan_remote.sh --wrist-lines`로 준다. 세 개가 다 있으면
     측면 카메라는 묻지 않는다.

### 계획 (held_vessel_relay는 끈다)

12-09 저녁부터: C는 TAMP 계획 없이 `rearrange.py`로 옮긴다(저자: "rearrange는 간단한 pick and place니깐 … 그냥 제어로 하자").
그래서 계획은 A→B와 B→C 두 개이고, 둘 다 붓는 방향(`--heading`, 손끝이 붓는 순간 향하는 base 방향)을 준다.
- `ST=0.45,0.05,0.047`: C가 붓기와 젓기를 받는 받침(37 mm + 폼 10 mm).
- `S0`: C의 시작 받침(37 mm, 스팟 시트의 한 자리).
- `W0`: 시작 전에 wrist로 잰 A, B, C 파일. `W1`: C를 옮긴 뒤 다시 잰 파일.
- 손목 복구는 팔을 움직이므로 `--no-recover`를 쓴다.
```
cd ~/sdl_ws/src/sdl_project
source ~/real_cell_runs/abc_20261209/env_nocams.sh
PUG=scripts/real_cell/plan_until_good.sh
# A→B: C가 그 transfer 때 서 있을 자리에서 (막는 경우 W1, 안 막는 경우 W0)
$PUG $OUT/plan_ab --grams 30 --heading -32 -- --perceive --no-recover --wrist-lines $W --from beaker1 --to beaker2 \
  --support $S0 --support $ST --pan 0.37,0.31 --material liquid --grams 30 --posture-warn
# B→C: C가 ST에 있을 때 (W1)
$PUG $OUT/plan_bc --grams all --heading -95 -- --perceive --no-recover --wrist-lines $W1 --from beaker2 --to beaker3 \
  --support $S0 --support $ST --pan 0.37,0.31 --material liquid --grams all --posture-warn
```
- 12-09 시뮬(`--assume`, side 카메라 없음, A 상자 (0.350, −0.305), B 팬 (0.376, 0.289) 주둥이 −73°, C (0.45, 0.05)):
  A→B −32°는 3/3(기울기 69/69/60°), B→C −95°는 4/4(92°, 0.1 rad 여유). 붓는 방향 없이는 B→C가 34–72°에서 멈췄다.
- `--heading`을 주면 플래너 안의 기울기 거름(`SDL_POUR_MIN_REACH_DEG`)은 끄고 preview가 판정한다.
- C 옮기기 오프라인 검사: 스팟 18곳 모두에서 (0.45, 0.05)로 15 mm 이상 떨어져 통과(`~/real_cell_runs/abc_20261209/rearrange_all_spots.sh`).
- 채점은 `--material`이 있으면 컨트롤러의 align 거리로 판정한다(≤ 84.9 mm). 계획의 붓기 시작점은 그 align이 짧아지는 자리로 잡힌다(`SDL_POUR_AXIS_OFFSET_M` 0.055).
- 시드를 `preview_plan.py --full`로 본다. SHORT, 카메라 스탠드 접촉, j3 +3 rad대의 큰 회전은 피한다.
- task_params (같은 계획에서 g만 바꿔 쓴다):
  ```
  scripts/real_cell/check_replay.py AB/deliver/traj_realcell_seedN --transfer --material liquid --grams 10 --home-via moveit --write-params AB/deliver/traj_realcell_seedN.w10.task_params.yaml
  scripts/real_cell/check_replay.py BC/deliver/traj_realcell_seedN --transfer --grams all --home-via moveit --write-params BC/deliver/traj_realcell_seedN.all.task_params.yaml
  ```
  C move는 plan_remote가 쓴 `traj_realcell_seedN.task_params.yaml`을 그대로 쓴다.

### 매 run

1. **되돌리기**
   - A: 빨간 물을 같은 양으로 채워 상자의 표시 자리에 둔다. 양을 적는다(12-07 run 3: 많이 채우면 처음에 쏟아졌다).
   - B: 비우고 닦아 판의 표시 자리에 둔다. 저울을 손으로 0에 맞춘다. RS232로는 tare가 안 되고, 음수면 붓기 목표가 거부된다(12-07 run 2).
   - C: 비우고 파란 물을 채워 `S0` 받침 위에 둔다. 태그 판 방향도 같게 한다.
   - 공구: AG-95가 달려 있고 stir rod는 랙에 있다.
2. **확인:** `layout_check.py --support c=$S0 --support s=0.6,0.0 --expect beaker1=box --expect beaker2=pan --expect beaker3=c`
3. **held_vessel_relay 켜기:** `ros2 run sdl_cell_tasks held_vessel_relay`. source는 run_chain이 정한다.
4. **녹화 시작:** `scripts/real_cell/pn64_bag.sh start abc_r01_w10`과 손 카메라.
   - PN64에 `~/bags/<날짜>_<label>`로 쌓인다. 12-07 체인 bag의 토픽에 붓기 feedback과 컨트롤러 상태를 더했다.
   - 30분이 지나면 스스로 멈춘다.
5. **실행:** 먼저 같은 명령에 `--check-only`를 붙여 본다(아무것도 움직이지 않는다). 그다음 "계획을 실제 로봇으로 실행할까요?"를 묻고, 저자의 go가 있을 때만 `--check-only` 없이 실행한다. 나눠 부를 때마다 다시 묻는다.
   ```
   cd ~/sdl_ws/src/sdl_project/scripts/real_cell
   C="--source beaker1 --receiver beaker2 --receiver2 beaker3 --out $OUT/run_01 --run 1"
   # C가 A를 막을 때 (B1–B9): C 먼저 옮기고 멈춤 → wrist로 다시 재고(W1) A→B, B→C 계획 → 나머지
   ./run_chain.py --rearrange-to $ST --survey $W0 $C --case c_blocks_a --stop-after rearrange
   ./run_chain.py $AB --params2 $BC $C --grams 30 --tip-z 0.0387 --bringup-log $OUT/bringup_N.log
   # C가 막지 않을 때 (N1–N9): A→B 하고 C 옮기고 멈춤 → 다시 재고(W1) B→C 계획 → 나머지
   ./run_chain.py $AB --rearrange-to $ST --survey $W0 $C --case c_clear --grams 30 --stop-after to_stir_spot
   ./run_chain.py --params2 $BC $C --tip-z 0.0387 --bringup-log $OUT/bringup_N.log
   ```
   - `--rearrange-to X,Y,H --survey W0`가 `--move BASE`를 대신한다. 막는지 판정, 계획 대조, 기록 모두 W0의 C·A 위치와 두 받침을 쓴다.
   - `--tip-z 0.0387`: 저자 12-09 run_02를 보고 0.0487에서 1 cm 내림("1cm 더 내려가서 해야 돼"). 47 mm 받침 위 C(바닥이 z 0.032로 보임)에서 rod 끝이 바닥 위 약 7 mm다. 실물에서는 `stir.py --dry-run`으로 먼저 본다.
   - 예전 방식(`--move BASE`, TAMP 계획 재생)도 그대로 된다.
   - **빈 플랜지에서 시작 (저자 12-09):** 첫 호출에 `--begin rack --end dock`를 붙인다. 체인 맨 앞에 `ag95_from_rack`(`tool_change.py undock ag95 --home`)이 들어가고, 끝은 stir rod를 랙에 두고 빈 플랜지로 홈에 간다. 다음 run도 같은 상태에서 시작한다.
   - **젓기 위치 `--stir-at X,Y,Z` (12-09 run_03):** 홈에서는 손목 카메라가 (0.45, 0.05)에 태그 판 40°로 놓인 C의 태그를 못 읽는다. run_03의 첫 젓기도 이것으로 멈췄다. 그래서 W1 측정의 C 줄(바닥 중심 x, y, z)을 `--stir-at`으로 준다. 그러면 `stir.py --at`으로 가고, 높이는 `--tip-z`가 정한다.
6. **녹화 멈춤:** `scripts/real_cell/pn64_bag.sh stop`. 그리고 메모(물 높이, 눈으로 본 것)를 `run_NNN.json`의 `note`에 더한다.

순서 제안: g와 경우를 섞어 미리 정해 둔다. 예: 10b, 30c, 50b, 10c, 30b, 50c …. 시간이 지나며 달라지는 것(물 온도, 비커 젖음)이 g별 차이와 섞이지 않게 하기 위해서다.

### 분석

- `workflow_stats.py $OUT --out $OUT/report.md --csv $OUT/runs.csv`
  - 경우별 decision, 단계별 성공률(Wilson 95 %), 경우별 완료, g별 붓기 오차, g별 B→C(B에 남은 양, 걸린 시간), 실패 목록.
  - g끼리 섞지 않는다.
- 손 카메라: `film_sync.py VIDEO BAG`이 PN64 bag의 `/joint_states`로 시각을 맞춘다.
- `render_run_video.py`는 bag_run.sh 디렉터리 형식(2_replay, plan_remote_2.log)을 기대한다. PN64 bag을 바로 쓰지는 못한다(아직 안 고침).

### 실물로 아직 안 한 것

- transfer2(pour-all), C의 stir, 두 transfer 연속, 체인 안의 C move.
- B→C에서 B 주둥이의 방향.

### 받침 두 개를 넣은 시뮬 (12-09 0시, `~/real_cell_runs/sweep_20261208_abc/sweep_supports.sh`)

조건: 위치는 가정값(`--assume`), 30 g / pour all, 시드 4개. 기울임 한계는 `preview_plan.py --full`로 계산했다(팔은 안 움직인다).

| 계획 | run | 계획됨 | 채점 통과 | 통과한 시드의 기울임 한계 |
|---|---|---|---|---|
| A→B, 막는 경우 (C는 stir 자리, (0.515, −0.23) 받침은 빈 채) | 20261208-235939 | 4/4 | 2 (s1, s3; j3 +2.8/+3.4) | 46°, 53° |
| B→C, 막는 경우 | 20261209-001103 | 4/4 | 4 | 67°, 45°, 22°, 22° |
| A→B, 안 막는 경우 (C는 (0.47, −0.10), stir 자리 받침은 빈 채) | 20261209-002105 | 4/4 | 3 (모두 j3 +2.8–3.7) | 47°, 50°, 55° |
| B→C, 안 막는 경우 | 20261209-003215 | 4/4 | 4 | 42°, 36°, 44°, 18° |

비교: 실물로 붓기가 된 두 계획의 기울임 한계는 64°(12-06, 20261206-231435 s0)와 66°(12-07, 20261207-154854 s0)다. 12-07 run 4는 30 g을 최대 51.5°에서 마쳤다. 빈 받침이 없던 12-08 A→B(233147)는 65°, 50°, 55°였다.

**B→C가 막힌다:**
- pour-all(drain law)은 `end_tilt` 1.75 rad(100°)까지 기울이고, 거기에 닿지 못하면 실패로 끝난다(pouring_controller.yaml 주석).
- B→C 계획 8개의 기울임 한계는 18–67°다.
- 54 mm 비커를 r 25 mm, 높이 70 mm 원통으로 보고 계산하면, 입구 아래에 남는 물은 67°에서 약 37 g, 55°에서 약 67 g, 80°에서 약 11 g이다. 주둥이와 테이퍼는 뺀 기하 추정이다.
  - 그러니 10 g·30 g 붓기 뒤의 B는 67°까지 기울여도 거의 안 나온다.
  - 끝까지 부으려면 90° 가까이 기울일 수 있는 계획이 필요하다.
- 채점(align)은 이 기울임 한계를 보지 않는다. 그래서 8개가 모두 통과했다.

**A→B도 여유가 줄었다:** 통과한 계획의 한계가 46–55°로, 실물로 성공한 계획(64–66°)보다 낮다. 50 g은 30 g보다 더 기울여야 하므로 더 위험하다.

### B·C 위치 무작위 시뮬 (12-09 새벽, `~/real_cell_runs/sweep_20261209_layout/`)

저자 요청: "B랑 C 초기위치를 어떻게 세팅해야 되는 지 … 어디가 잘 플래닝이 되는지 알아봐".

조건:
- B는 저울 판 위치로 보고 저울째 옮겼다(몸체 방향 0, 판 높이 0.079). 범위는 x 0.28–0.47, y 0.12–0.32.
- C는 B→C를 붓는 자리(stir 자리)에 37 mm 받침과 함께 놓았다. 범위는 x 0.40–0.61, y −0.15–0.16이고, 로봇 base에서 0.40 m 이상이다.
- 저울 몸체와 받침은 bench 안에 있고, 고정물(D 상자, 랙 셋, cam2 받침)과 서로에게서 15 mm 이상 떨어진다.
- 4000개 후보 중 서로 가장 멀리 떨어진 21개를 골랐다(0번은 지금 배치 B (0.37, 0.31), C (0.6, 0)).
- 위치는 모두 `--assume`이다. 빈 받침은 넣지 않았다. 카메라가 태그를 보는지는 확인하지 않았다.
- B→C는 pour all, 시드 3개. A→B는 30 g, 시드 2개.
- 기울임 한계는 `reach.py`(preview_plan의 pour_reach, B→C는 상한 100°, A→B는 69°)로 계산했다. drain law 경로는 근사다.
- 주의: 처음 `reach.py`는 상한까지 다 간 계획을 "no pour found"로 적었다. 04:13에 고쳤고, 그 전 줄은 `reach_fix.csv`로 다시 계산했다. 표는 `summarize.py bc 100` / `summarize.py ab 64`로 낸다.

**B→C: C가 로봇에 가까울수록 많이 기울인다.** 통과한 56개 계획에서 기울임 한계와 C의 반경 r의 상관은 −0.72였다. |B−C| 거리와의 상관은 −0.40이다.

| C 반경 r | 통과 계획 | 기울임 중앙값 | ≥90° | 100° |
|---|---|---|---|---|
| 0.40–0.44 m | 14 | 81° | 4 | 1 |
| 0.44–0.48 m | 8 | 93° | 4 | 3 |
| 0.48–0.52 m | 6 | 80° | 0 | 0 |
| 0.52–0.58 m | 8 | 60° | 1 | 1 |
| 0.58–0.62 m (지금 stir 자리 (0.6, 0)) | 20 | 45° | 0 | 0 |

- 가장 좋은 배치는 10번(B (0.344, 0.204), C (0.468, 0.032))이다. 시드 3개가 100°, 100°, 93°였다.
- 그래도 100°에 닿은 계획은 통과한 56개 중 5개뿐이다. C를 당기면 확률이 크게 오르지만 보장되지는 않는다. 막히는 이유는 여전히 대부분 j6 하한이다.
- 많이 기울이는 B→C 계획은 B를 집으러 가는 스윙에서 side_1 카메라 받침(근사 원기둥)에 최대 −73 mm 겹친다. 근사 모델이므로 실물에서 눈으로 간격을 본다.
- `stir.py --offline`(xacro만 쓰고 로봇에는 연결하지 않는다)으로 보면, (0.6, 0)과 r 0.42–0.50의 후보 7곳 모두 rod stir의 IK가 풀린다. 충돌은 보지 않았다.

**A→B 30 g: 어디서나 대체로 된다.** 21개 배치 42개 시드 중 38개가 채점을 통과했다.
- 통과한 38개 중 20개가 상한 69°까지 갔고, 가장 낮은 것은 21°였다. 12-07 run 4의 30 g은 51.5°에서 끝났다.
- j3 큰 스윙(+2.8 rad 이상)이 14개 배치에서 나왔다. 지금 배치(0번)는 2/2 통과, 65°·69°이고 j3 스윙이 없다.
- 계획이 안 된 경우: 6번 0/2, 1번 1/2(RuntimeError).

**후속 (12-09 09:42 시작, `sweep2.sh` → `results2.csv`):**
- B는 지금 저울 자리 (0.37, 0.31)에 두고, C의 B→C 자리를 6곳(r 0.42–0.50)에 놓고 시드 4개씩 돌린다.
- 10번 배치를 시드 3–5로 한 번 더 돌린다.
- C를 각 자리에 둔 채 A→B를 돌린다.
- `sweep2.sh`는 원래 06:02에 시작했어야 했다. 그런데 대기 루프(`pgrep -f "\./sweep.sh"`)가 자기를 띄운 셸의 명령 줄과 맞아서 09:42까지 기다렸다.

**후속 B→C 결과 (10:48 끝, `summarize2.py fbc 100`):** B는 지금 판 자리 (0.37, 0.31)다.

| C 자리 | r | 통과 | 기울임 한계 (시드 0–3) |
|---|---|---|---|
| (0.42, 0.00) | 0.420 | 4/4 | 79, 59, 89, 74 |
| (0.45, 0.05) | 0.453 | 4/4 | 92, 54, 82, 55 |
| (0.47, 0.03) | 0.471 | 4/4 | 88, 53, 45, 53 |
| (0.50, 0.00) | 0.500 | 4/4 | 76, 58, 43, 55 |
| (0.44, −0.10) | 0.451 | 4/4 | 87, 51, 91, 53 |
| (0.42, 0.12) | 0.437 | 4/4 | **100**, 63, 50, **100** |
| 10번 배치 다시 (B (0.344, 0.204), C (0.468, 0.032)), 시드 3–5 | 0.469 | 3/3 | 79, 89, 81 |

- 100°에 닿은 계획은 27개 중 2개였다(C (0.42, 0.12)). 10번 배치의 첫 결과(100, 100, 93)는 시드 운이 컸다.
- **C를 당기는 것만으로는 pour-all이 안 된다.** 막히는 곳은 여전히 j6 하한이다. 계획이 B를 넘겨받는 자세(handover)에서 j6에 기울일 여유를 남기도록 고르거나, drain `end_tilt`를 다시 정해야 한다.
