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
  - **남은 것:**
    - 반경 실측(지금 0.09는 임시값)
    - pour dry run으로 `grasp_depth` 확인
    - 원격 플래닝 PC에 이 변경이 들어간 checkout
