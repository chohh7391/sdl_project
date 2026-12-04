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
| stir | `stir.py --vessel E --rod-length L` | 노트북 | 됨 (rod 길이 대기) |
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

## 결정이 필요한 것

- **D1 단(platform).** AG-95 수평 측면 파지는 손목 몸체가 파지점보다 약 58 mm 아래로 내려와서, 벤치 위
  비커는 못 잡는다(지금 beaker1이 70 mm 받침 위에 있는 이유). 세 비커가 랜덤으로 놓이는 범위와 "범위 밖" 주차
  zone 전체가 **약 70 mm 높이의 단** 위여야 한다. 단의 크기·위치(로봇 base 기준), 저울과의 거리.
- **D2 실기 grid.** 원고의 규칙은 12칸 grid(G1·G2 양옆, G3–G7·G8–G12 앞 두 줄; 시뮬 한 칸 30 cm)에서 "막는다"를
  판정한다. 실기 단 위에 같은 위상의 grid를 몇 cm 칸으로 깔지, 어느 칸이 저울(=stirrer zone)·workspace edge·
  open area·plate zone인지. 배치표 30개는 이 grid 위에서 경우별로 나눠 만든다.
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
