# 툴 체인저 1단계: 실기 하드웨어 점검 (Magbot + AG-95 USB + 거치대)

리비전 2라운드(Access-2026-51865) 실기 실험의 첫 단계. 30회 워크플로를 돌리기 전에 하드웨어
세 가지를 실기에서 하나씩 확인한다: **AG-95가 USB-RS485로 움직이는가**, **Magbot이 DO 펄스로
붙고 떨어지는가**, **거치대에서 툴을 내려놓고 집어 오는가**. 셀 overlay(`ros2_cell_ws`)는 아직
core v0.1.0에 묶여 있으므로, 이 단계는 **core의 bringup만** 쓴다.

필요한 core: `~/ros2_ws/src/cho_robot_project` 브랜치 `fr5-tool-changer`(GitHub main v0.2.0 +
FR5 ServoJ 큐 수정 + tool I/O + `cho_hardware_dh_gripper`), `~/ros2_ws`에 빌드된 상태.

## 0. 공통

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
cd ~/sdl_ws/src/sdl_project/scripts/real_cell
```

`tool_change.py`, `flange_path.py`는 pinocchio를 쓰므로 `PYTHONNOUSERSITE=1`을 붙여 실행한다
(`~/.local`의 numpy 2.x가 pinocchio import를 깬다). `dh_gripper_probe.py`는 반대로 pyserial이
`~/.local`에만 있으므로 붙이지 않는다(또는 `sudo apt install python3-serial`).

## 1. AG-95 (USB-RS485, 로봇 bringup 없이)

1. 어댑터를 꽂고 경로 확인: `ls -l /dev/serial/by-id/` → 어댑터 항목. 사용자가 `dialout` 그룹이어야
   한다(`groups`; 아니면 `sudo usermod -aG dialout $USER` 후 재로그인).
2. 그리퍼 24 V 전원.
3. 프로브(모든 프레임이 출력된다):
   ```bash
   P=/dev/serial/by-id/<어댑터>
   ros2 run cho_hardware_dh_gripper dh_gripper_probe.py --port $P status
   ros2 run cho_hardware_dh_gripper dh_gripper_probe.py --port $P init      # 조가 움직인다
   ros2 run cho_hardware_dh_gripper dh_gripper_probe.py --port $P move 1000 # 0 닫힘 ~ 1000 열림 (확인)
   ros2 run cho_hardware_dh_gripper dh_gripper_probe.py --port $P move 0
   ```
   - 응답이 없으면 baud/slave id(기본 115200/1), A/B 선, 24 V 확인.
   - **1000이 열림인지 눈으로 확인.** 반대면 `fr5_stage1.config.yaml`의 `percent_at_closed: 100`,
     `percent_at_open: 0`으로 바꾼다.
4. `fr5_stage1.config.yaml`의 `gripper_config.port`에 by-id 경로를 적는다.

## 2. bringup (tool I/O 켜짐, AG-95는 USB)

```bash
ros2 launch cho_bringup_fr5 bringup_real_moveit.launch.py \
  config_file:=$HOME/sdl_ws/src/sdl_project/scripts/real_cell/fr5_stage1.config.yaml \
  floor_size:=0.78,0.84,0.10 floor_position:=0.267,0.0,-0.05
```

`floor_*`: MoveIt의 바닥을 실제 벤치(x 780 × y 840 mm, base 중심이 −x 모서리에서 123 mm, y 가운데)로
줄인다. 기본값 4×4 m 판이면 +x 모서리 밖에 매달려 거치된 AG-95(상판보다 약 200 mm 아래) 자세가 전부
충돌로 판정되어 거치대 쪽 MoveIt 이동이 거부된다. 윗면은 z 0으로, 실제 상판(−0.013)보다 13 mm 위의
여유를 그대로 둔다. 모서리 밖 공간에는 아무것도 없는 것으로 보므로, 거치대와 카메라 마운트는 MoveIt이
모른다.

로그에서 확인:
- `Tool I/O on gpio 'tool_io': control-box digital outputs 0-15.`
- `'ag95_usb': ... already initialised` 또는 `initialising`(이때 조가 움직인다) → `active at N per mille`
- spawner가 `gripper_controller`, `tool_io_controller`를 활성화

그리퍼 확인(조가 열리고 닫혀야 함):
```bash
ros2 action send_goal /gripper_controller/gripper cho_interfaces/action/Gripper "{grasp: false}"
ros2 action send_goal /gripper_controller/gripper cho_interfaces/action/Gripper "{grasp: true}"
```

## 3. Magbot 펄스 (팔은 움직이지 않음)

**툴을 손으로 받친 상태에서** 한다 — release 펄스는 툴을 떨어뜨린다.

1. 펜던트 IO 화면에서 Magbot 흰선(ON)/녹선(OFF)이 물린 DO 번호를 확인한다. 매뉴얼 기본은 DO0/DO1;
   다르면 `tool_rack.yaml`의 `lock_do`/`release_do`를 고친다.
2. ```bash
   PYTHONNOUSERSITE=1 python3 tool_change.py release   # 툴이 떨어진다 (받칠 것)
   PYTHONNOUSERSITE=1 python3 tool_change.py lock      # 툴을 대면 붙는다
   ```
   각 줄의 `code 0`과 `outputs 0x....`(펄스 뒤 0으로 돌아와야 함)를 본다. 로그는
   `~/real_cell_runs/tool_change/log.csv`.

## 4. 거치대 티칭 (슬롯당 한 자세)

슬롯 이름: `ag95`, `stir_rod`. 각 슬롯을 **docked 자세**(플랜지가 거치대의 툴과 결합된 자세) 하나로
가르친다. 위쪽 접근점은 거기서 `--approach`(기본 위로 8 cm, base 기준)만큼 직선으로 올라간 곳이다.

1. bringup을 끄고 펜던트로 팔을 docked 자세로 옮긴다(툴 축이 삽입 방향과 맞게).
2. bringup을 다시 켠다(측정 자세를 그대로 붙잡고 아무것도 명령하지 않는다).
3. ```bash
   # AG-95: 포크가 플랜지 아래를 받치므로, 툴을 단 플랜지는 위로 못 빠진다 -> exit 구간을 순서대로.
   # ** 실제 거치대에서 맞춘 값(2026-12-03)은 §8. 아래는 설계값이다. **
   # 값은 거치대 README(hardware/ag95_rack/)와 그 생성기가 출력하는 명령을 따른다. 2026-12-02 실측 반영본:
   PYTHONNOUSERSITE=1 python3 tool_change.py teach ag95 --approach 0,0,0.08 \
     --exit 0,0,0.0027 --exit -0.076,0,0 --exit 0,0,0.08
   PYTHONNOUSERSITE=1 python3 tool_change.py teach stir_rod --approach 0,0,0.15
   PYTHONNOUSERSITE=1 python3 tool_change.py show
   ```
   `show`는 각 슬롯의 직선 경로(approach와 exit 각 구간)를 IK로 풀어 보인다. 특이점·관절 한계·관절
   점프가 있으면 `REFUSED`와 이유가 나오니 자세나 경로를 바꿔 다시 가르친다.
   - **AG-95 거치대 모양**(작성자 스케치, 2026-12-02): +x 모서리를 무는 C 클램프, 모서리 밖에 선 기둥,
     로봇 쪽으로 되돌아오는 ㄱ자 빔. 빔 끝 포크의 U 슬롯은 로봇 쪽(−x)으로 열려 있다. 그리퍼는 조를 닫고
     매달리며, 닫힌 조 끝은 상판보다 30 mm 높다. 그래서 거치 중에도 빼는 중에도 상판 아래로 내려가지 않는다.
   - **exit** = 툴을 단 플랜지가 슬롯을 떠나는 길, docked에서 시작하는 직선 구간들(base 기준, m):
     - 포크에서 들어 올림(LIFT 2.7 mm: 2 mm 플레이트라 스톱이 1.2 mm까지)
     - 로봇 쪽(−x)으로 빼기(76 mm)
     - 수직 상승 0.08 m: MoveIt은 거치대를 모르므로, 빔 위로 올라온 다음에 넘긴다
   - 위 LIFT·빼기 값은 설계값이다. 실제로 쓰는 값은 `tool_rack.yaml`에 있다.
     2026-12-06 다시 출력한 거치대에서는 리프트 4 mm, 빼기 100 mm, 넣기는 seat 위 4 mm에서 126 mm다.
   - **거치 자세** (설계값. 디스크 두께 7 mm와 상판 두께 29 mm는 2026-12-02에 쟀다. 실제 결합 자세는 `tool_rack.yaml`의 docked):
     - 그리퍼 축: x 0.705, y ≈ 0
     - 포크(플레이트 아랫면): z 0.2298, 볼트로 +0.020 / +0.040 올릴 수 있음
     - **J6는 0° 근처로** 맞춘다. −172° 쪽으로 걸면 J6 ±175° 한계에 가깝다.
   - **2026-12-02 IK 확인:**
     - 세 높이 모두 approach와 exit가 계획된다(J6 ≈ 8°).
     - 거치 x 한계는 0.81 / 0.79 / 0.78로, 0.705에서 7 cm 이상 여유가 있다.
     - 로봇 쪽으로 빼는 경로는 도달 범위를 줄이지 않는다. 낮은 포크에서 옆이나 바깥으로 빼던 예전 안은, 상판
       아래에서 0.22 m 올라오는 구간이 팔의 도달 한계에 걸렸다.
   - exit이 있으면 undock은 위 → 하강 → lock → exit 순서이고, dock은 exit 끝 → exit 역순 → release → 위로
     빠진다. exit이 없는 슬롯(stir_rod)은 지금처럼 approach 직선 하나로 오가며, 빈 플랜지는 항상
     approach로 오간다.
   - 각 구간은 끝에서 멈춘다(구간마다 코사인 속도).

## 5. 툴 교체

먼저 `--dry-run`으로 경로만 확인하고, 그다음 실제로:
```bash
PYTHONNOUSERSITE=1 python3 tool_change.py dock ag95 --dry-run
PYTHONNOUSERSITE=1 python3 tool_change.py dock ag95            # AG-95를 거치대에 두고 놓는다
PYTHONNOUSERSITE=1 python3 tool_change.py undock stir_rod      # 막대 툴을 집어 온다
PYTHONNOUSERSITE=1 python3 tool_change.py change stir_rod ag95 # 막대를 두고 AG-95를 다시 집는다
```
- 위쪽 접근점(dock에 exit이 있으면 exit 끝)까지는 MoveIt(`--via direct`면 관절 공간 직선). 그다음
  approach와 exit 구간은 trajectory controller로 직선, 코사인 속도(최고 `--approach-speed`, 기본 20 mm/s →
  8 cm 6.3 s)로 움직이고 구간 끝마다 멈춘다.
- MoveIt의 그리퍼 모델은 툴 교체와 상관없이 늘 AG-95(+툴체인저)다. 빈 플랜지나 막대 툴일 때도 AG-95가 달린
  것으로 계획하므로 대체로 보수적이지만, 거치대 근처에서는 거치된 실물과 MoveIt의 그리퍼가 같은 자리에 겹쳐 보인다.
- 결합 여부를 알려주는 센서는 없다: **들어 올린 뒤 툴이 붙어 있는지 눈으로 확인**하고 영상에 남긴다.
- AG-95가 플랜지에서 빠지면 로봇 컨트롤러가 아는 부하(펜던트의 툴 부하 설정)와 실제 부하가
  AG-95 무게만큼 달라진다. 빈 플랜지로 올라올 때 충돌 감지가 걸리면 펜던트 부하 설정을 확인한다.

## 6. 반복 신뢰도

`change stir_rod ag95` / `change ag95 stir_rod`를 번갈아 N회(예: 10회) 돌리고, 매회 결합을
눈으로 확인해 기록한다. `log.csv`에는 단계별 성공/실패와 펄스 결과가 남는다. 실패가 나면 그 자리에서
멈추고 원인(위치 오차, 펄스, 결합)을 적는다.

## 7. 손목 D435 마운트와 태그 보드 (카메라 캘리브레이션 준비)

### 이전 기록 (2026-09-22 ~ 10-03)

- **보드**: 흔히 "ArUco 시트"라고 부른 A4 한 장이다. 정체는 AprilTag tag36h11로, id 10–15 여섯 장이
  2열 × 3행으로 놓여 있다. 태그 70 mm, 간격 87.5 mm이고, 블록 네 모서리에 십자표가 있다.
  - 원본은 `~/ros2_ws/src/cho_robot_project/cho_sensor/cho_camera_calibration/targets/tag36h11_board_70mm_a4.pdf`이고,
    사본이 `hardware/apriltag/`에 있다.
  - 형상은 같은 패키지의 `config/tag_board_70mm.yaml`에 있다.
  - 이 PC의 프린터는 A4를 91.92 %로 줄여 찍는다. PDF는 그만큼 미리 키워 두었으므로 같은 방식으로 인쇄한다.
  - 다른 프린터에서는 `hardware/apriltag/tag36h11_board_70mm_a4_actual_size.pdf`를 **100 %(맞춤 끄기)**로 인쇄한다.
    두 PDF 모두 렌더링해서 태그 6개를 검출해 확인했다(2026-12-03). 원본은 종이 위 76.15 mm, 실제 크기판은 70.0 mm, 간격 87.5 mm다.
  - 인쇄 후 확인: 자가 100.0 mm인지, 십자표 사이가 175.0 × 262.5 mm인지 잰다.
- **절차**: cho_camera_calibration README의 "Hand-eye"를 따른다.
  1. `record_board_views.py`로 손목 D435를 8개 자세(`cho_bringup_fr5/config/real/handeye_poses.yaml`)에 둔다.
  2. 각 자세에서 보드 모서리 픽셀을 기록한다.
  3. `solve_hand_eye.py`가 손목 hand-eye, 보드 자세, side_1/side_2를 한 번에 푼다.
  4. 결과는 `camera_extrinsics.yaml`(코어와 셀 overlay)에 들어간다.
- **보드가 있던 자리**: 열 번 남짓 풀 때마다 같은 자리로 나왔다.
  - base (0.349, −0.005), z −0.011, yaw −0.1 ~ −0.5°
  - 마지막: 10-03 14:31, (0.34900, −0.00458, −0.01125), −0.46°
  - `handeye_poses.yaml`은 이 자리를 둘러싸도록 만든 자세다.

### 보드를 같은 자리에 붙이기: `board_place.py`

로봇이 닫힌 조 끝을 각 목표점 위 5 mm(`--hover`)에 세운다. 그 밑에 종이를 맞춰 붙인다.

- 기본 목표는 **인쇄된 십자표**다. 태그 기준으로 정확하다.
- `--paper`를 주면 A4 종이 모서리를 겨눈다.
  - 이 경우 인쇄가 종이 가운데에 있다고 가정한다.
  - 쓰기 전에 십자표가 짧은 변에서 17.5 mm, 긴 변에서 17.25 mm 떨어져 있는지 잰다.
- 보드 방향:
  - 왼쪽 열(10/12/14)이 로봇 쪽(−x)으로 온다.
  - 윗줄(10/11)이 +y로 온다.
  - 각 모서리는 옆에 있는 태그 번호로 부른다.

```bash
PYTHONNOUSERSITE=1 python3 board_place.py show            # 목표점과 IK. 팔은 움직이지 않는다
PYTHONNOUSERSITE=1 python3 board_place.py go 10 --dry-run
PYTHONNOUSERSITE=1 python3 board_place.py go 10            # 10 옆 십자표 위 5 mm
PYTHONNOUSERSITE=1 python3 board_place.py go 15            # 대각선 모서리. 두 점이면 자리와 방향이 정해진다
PYTHONNOUSERSITE=1 python3 board_place.py go 11            # 나머지 두 점은 확인용
PYTHONNOUSERSITE=1 python3 board_place.py up               # 안전 높이(상판 위 0.10 m)로 수직 상승
```

**동작 순서**
1. 지금 위치가 안전 높이보다 낮으면 먼저 수직으로 올라간다.
2. 목표 위로 이동한다. 기본은 MoveIt이고, `--via direct`면 관절 직선이다.
3. 95 mm를 직선으로 내려간다. 최고 속도 20 mm/s이고, 내려간 자리에서 멈춘다.

**쓰기 전에**
- 조는 미리 닫는다. 스크립트는 조를 움직이지 않는다.
- bringup은 §2처럼 띄운다(테이블 크기 floor).
- 조 끝 위치는 실행 중인 description에서 계산한다.
  - 손목 카메라 마운트를 달았으면 설정에도 켜야 한다. 그러지 않으면 조 끝이 4 mm 더 낮게 내려온다(아래).
  - `show`가 출력하는 "tip ... past the flange face"는 마운트가 없으면 371.6 mm, 있으면 375.6 mm다.
- 오프라인 확인(로봇 없이): `--offline`. 2026-12-02 기준 네 모서리와 중심 모두 IK가 풀린다.

### 손목 D435 마운트 (`hardware/fr5_d435_mount`, `mount_ir.stl`)

**장착 위치와 영향**
- 링(4 mm)이 플랜지와 Magbot 사이에 들어간다.
- 그래서 그 아래 전부, 곧 Magbot, AG-95, 조 끝이 4 mm 멀어진다.
- 펜던트 TCP도 같이 바꾼다.
- 다는 순간 `fr5_stage1.config.yaml`의 `tool_changer.camera_mount_deg`를 켠다(주석 해제).
  - 값은 카메라 팔의 방향이다. 플랜지 축 기준이며, tool_tcp +x에서 +y 쪽으로 잰 각도다.
  - 09-22에는 +y, 곧 90°였다.
  - `length`는 Magbot 자체 길이 0.1708 그대로 둔다. description이 링 4 mm를 더한다.

**켜면 바뀌는 것**
- 코어 description과 MoveIt:
  - 팔, 기둥, 카메라+받침이 각각 상자 하나씩 충돌체가 된다(2 mm 여유).
  - 그리퍼는 4 mm 바깥으로 간다.
  - 바닥 감시 envelope도 커진다.
- 플래너(cuTAMP): `SDL_WRIST_CAMERA_MOUNT_DEG=90`을 `plan_remote.sh` 앞에 붙인다.
  - 링 4 mm와 마운트 구가 들어간다. 반경(`SDL_GRIPPER_FLANGE_RADIUS_M`)이 있어야 한다.
  - Isaac, 점수 계산, monitor도 같은 값을 읽는다.
- pour controller: 따로 켜는 스위치가 없어 손으로 고친다.
  - `grasp_depth` 0.4416 → 0.4456
  - `hand_boxes`의 z 네 값 +0.004
- 달고 나서 조 끝 확인:
  1. 닫힌 조 끝을 상판(z −0.013)에 대고 bringup을 켠다.
  2. `python3 jaw_touchoff.py`를 실행한다.
  3. 플랜지 → 조 끝이 375.6 mm 근처면 맞다.

**2026-12-02 오프라인 점검**
- **거치대**: docked 자세에서 exit 세 구간과 빈 플랜지 approach 내내, 마운트(+카메라 몸체)가 AG-95 거치대 STL과 떨어진 거리.
  - 카메라 방향 0 / 90 / 180 / 270° 모두 29–31 mm다.
  - 카메라가 빔 윗면보다 27 mm 높이 지나간다. 방향은 무엇이든 된다.
- **Magbot과의 간격**: 카메라 몸체 렌즈 쪽 모서리는 축에서 36.3 mm, 플랜지 면에서 106–134 mm 아래에 있다.
  - Magbot master(Ø68)와는 공칭 2 mm 차이다.
  - 신호 블록 쪽 방위에는 카메라를 둘 수 없다.
  - 처음 끼울 때 손으로 돌려 보며 방향을 고른다. 그 방향이 `camera_mount_deg`다.
- **⚠ 가림**: 이제 AG-95 몸통이 카메라 렌즈보다 55 mm 아래에서 시작한다. 그래서 화면 가운데(광축 포함)를 AG-95가 가린다.
  - 예전에는 그리퍼가 플랜지 바로 밑에서 시작해 카메라 옆에 있었다. 이 마운트도 그걸 전제로 설계됐다.
  - `handeye_poses.yaml` 8개 자세에서 보드 태그 모서리 24개는 모두 화면 안에 들어온다.
  - 그러나 가리지 않은 것은 6–12개뿐이다. AG-95 몸통 상자 기준이고, Magbot 반경 34/45 mm 어느 쪽이든 같다.
  - **기존 자세로는 hand-eye가 되지 않는다.** 둘 중 하나가 필요하다.
    - 보드를 화면 아래쪽(카메라 쪽)에 두는 새 자세 세트
    - 손목 카메라 없이 side_1/side_2를 보드에 직접 푸는 방법
- **테이블 간격**: 같은 8개 자세에서 공구 최저점은 상판 위 63–148 mm다. 자세 사이 관절 직선 이동 중에는 48 mm다.

## 8. 첫 실기 사이클 (AG-95, 2026-12-03)

작성자가 단계마다 허락하는 방식으로 한 바퀴를 돌렸다. 순서는 장착 → 빼기 → home → 다시 걸기 → release →
재장착 → 빼기 → home이고, 각 동작은 아래 단일 명령으로 했다. 로봇을 움직이는 명령은 설명하고 허락을 받은 뒤에만 실행한다.

```bash
PYTHONNOUSERSITE=1 python3 tool_change.py lock | release
PYTHONNOUSERSITE=1 python3 tool_change.py line --by -0.126,0,0     # 지금 자리에서 직선 한 구간 (base, m)
PYTHONNOUSERSITE=1 python3 tool_change.py goto ag95 entry          # MoveIt으로 entry(또는 exit|approach) 끝점까지
PYTHONNOUSERSITE=1 python3 tool_change.py home                     # tool_rack.yaml의 home으로 (MoveIt)
```

**bringup.** AG-95 USB가 응답했다 안 했다 해서(24 V나 RS485 선 확인 필요) 그리퍼를 빼고 띄웠다.
`gripper_connection:=robot`을 주면 config의 `required: false`로 그리퍼 없이 계속 뜬다.
MoveIt 모델에는 AG-95와 툴체인저, 카메라 마운트가 그대로 들어간다.

```bash
ros2 launch cho_bringup_fr5 bringup_real_moveit.launch.py \
  config_file:=$HOME/sdl_ws/src/sdl_project/scripts/real_cell/fr5_stage1.config.yaml \
  gripper_connection:=robot floor_size:=0.78,0.84,0.10 floor_position:=0.267,0.0,-0.05
```

**작성자가 맞춘 값** (`tool_rack.yaml`의 `ag95`):

| | 값 | 이유 |
|---|---|---|
| 거치대 위치 | 축 x 0.712, **y 0.316** | 테이블 +x 모서리의 +y 쪽 끝. 설계의 y 0이 아니다 |
| docked | wrist3 (0.712, 0.316, 0.433) | 툴을 든 채 포크에 앉힌 자세. release 직전에 다시 teach |
| exit (툴을 든 채 나가기) | 4.3 mm 들기 → −x 126 mm → 위로 80 mm | 2.7 mm / 76 mm로는 부족했다 |
| entry (툴을 든 채 들어오기) | 위에서 내려와 docked +1 mm 높이로 +x 126 mm → 1 mm 내려 앉히기 | exit 높이(4.3 mm)로 넣으면 너무 높았다 |
| press | 1 mm | 출력한 거치대가 AG-95를 놓으면 약 1 mm 처진다. undock은 docked보다 1 mm 눌러 lock하고 다시 올라온 뒤 나간다 |
| approach (빈 master) | 위로 80 mm → −x 76 mm | slave 링이 master 안으로 약 20 mm 들어가므로 먼저 수직으로 뺀다 |
| home | 툴 수직, wrist3 (0.300, −0.128, 0.595) | 레지스트리 home 1은 툴이 11° 기울고 AG-95가 테이블에 가깝다. 녹화 궤적이 home 1에서 시작하므로 레지스트리는 그대로 두고 `tool_rack.yaml`에 따로 둔다 |
| 카메라 마운트 | `camera_mount_deg: 270` | 09-22와 반대 방향으로 달았다. 결합 자세에서 거치대 윗면보다 약 25 mm 위, 경로 내내 테이블 위 208 mm 이상 |

이제 `undock ag95` / `dock ag95`가 위 순서를 그대로 한다. 가짜 로봇으로 단계와 높이를 확인했고, 실기로는 아직 한 번에 돌려보지 않았다.
- **undock:** approach 끝 → +x 76 → 아래로 80(docked) → 1 mm 누르기 → lock → 1 mm 올리기 → 4.3 mm 들기 → −x 126 → 위로 80
- **dock:** entry 끝 → 아래로 83.3(docked +1 mm) → +x 126 → 1 mm 내려 앉히기 → release → 위로 80 → −x 76

```bash
PYTHONNOUSERSITE=1 python3 tool_change.py undock ag95 --home
PYTHONNOUSERSITE=1 python3 tool_change.py dock ag95 --home
```

**아직 맞지 않는 것: MoveIt 모델의 AG-95 길이.**
- FK와 터치오프(플랜지 → 조 끝 371.6 mm, 링 포함 375.6)로 계산하면, 결합 자세에서 조 끝이 상판보다 약 33 mm 아래여야 한다.
- 실제로는 위에 있다(작성자 확인).
- 그래서 빼낸 직후 높이에서는 MoveIt이 "floor와 gripper_base_link 충돌"이라며 home을 거부한다. exit의 마지막 80 mm 상승 뒤에는 계획된다.
- 링을 단 상태로 `jaw_touchoff.py` 터치오프를 다시 해서 `tool_changer.length`를 고쳐야 한다.


**반복 시험 (새 거치대, 2026-12-03 오후).**
- `dock ag95 --home` / `undock ag95 --home`을 번갈아 5사이클 돌렸다. 1–4사이클의 8개 명령은 모두 성공했고, 각각 49–50 s였다.
- 5사이클 dock에서는 release 뒤 빈 master가 18 mm 올라가다가 막혔다. j3 추종 오차가 0.1 rad를 넘었고, 작성자가 비상정지를 눌렀다.
- **원인은 거치대에 낀 AG-95 케이블이었다(작성자).** 케이블은 거치대에 걸리지 않게 늘어뜨린다(`hardware/ag95_rack` README).
- 그 전에 결합 자세를 +x로 1 mm 옮기고(release를 조금 더 안쪽에서 하도록, 작성자), entry 높이를 +4 mm로 바꿨다.

## 9. 첫 실기 사이클 (막대 툴, 2026-12-04)

작성자가 펜던트로 빈 master를 거치대의 막대 툴 와샤 위에 앉혀 teach했다. 그 자리에서 한 단계씩 허락을 받아 돌렸다.

**undock (teach 자세에서).**
- lock → 위로 3.5 mm → −x 52 mm → 더 빼기 (작성자) −x 30 mm → 위로 120 mm → home. 모두 성공했다.
- 설계(`hardware/stir_tool` README)의 52 mm로는 모자라서, 빼는 거리는 **82 mm**다.
- 위로는 171.5 mm 대신 120 mm만 올린다. 결합 자세에서 wrist3가 0.393이라 120 mm면 0.517이 된다.
  MoveIt의 AG-95 모델(wrist3 아래 0.4756)이 바닥보다 41 mm 위에 오고, home이 계획된다.

**teach 자세는 2.4° 기울어 있었다.**
- FK로 보면 툴 축이 수직에서 2.44° 기울었다. AG-95 docked teach(12-03)도 2.24°였다.
- 툴 좌표계에서 본 기울기 방향은 둘이 0.3° 안으로 같다. 둘 다 j5가 90°에서 약 2.3° 벗어나 있다.
- 그래서 손 teach의 우연한 오차라기보다 계통적인 원인일 수 있다. 후보는 자석면과 플랜지 축 사이의 쐐기, 또는 j5 영점이다. 아직 확인하지 않았다.
- 작성자 결정: 막대 툴 결합 자세는 **수직**으로 쓴다. `tool_rack.yaml`의 `stir_rod` docked는 teach 자세를 뿌리 자리(base z 0.181) 중심으로 2.44° 돌린 것이다. 와샤 높이에서 옆으로 약 0.5 mm 움직인다.

**dock (수직 자세로).**
- 툴을 든 채 MoveIt으로 접근 끝 → 아래 120 → +x 82 → 아래 3.5 (수직 결합 자세) → release → 위 3.5 → −x 82 → 위 120 → home. 모두 성공했다.
- 작성자 평: "release 단계 좋았어."

```bash
PYTHONNOUSERSITE=1 python3 tool_change.py goto stir_rod approach         # MoveIt으로 접근 끝까지
PYTHONNOUSERSITE=1 python3 tool_change.py leg stir_rod approach 3 in     # 3 → 2 → 1 in, 그다음 lock|release
PYTHONNOUSERSITE=1 python3 tool_change.py leg stir_rod approach 1 out    # 1 → 2 → 3 out, 그다음 home
```

**undock (수직 자세로).** 빈 master로 접근 끝 → 아래 120 → +x 82 → 아래 3.5 → lock → 위 3.5 → −x 82 → 위 120
→ home. 모두 성공했다. 이제 한 바퀴가 `undock stir_rod --home` / `dock stir_rod --home`과 같은 순서다
(`stir_rod`는 approach와 exit가 같고 entry가 없다). 이 단일 명령으로는 아직 돌려 보지 않았다.

**속도 (2026-12-04).** `--joint-speed`(MoveIt 이동, 기본 0.25 rad/s)를 새로 넣었다. 직선 40 mm/s, MoveIt 0.5 rad/s로
`dock stir_rod --home`과 `undock stir_rod --home`이 각각 35 s에 끝났다(20 mm/s, 0.25 rad/s로는 약 55 s).
남은 시간은 대부분 MoveIt 두 구간(시작 포함 약 10 s, home 약 7 s)이고, bringup의 MoveIt 속도·가속도 배율 0.25가 그 한계다.

```bash
PYTHONNOUSERSITE=1 python3 tool_change.py dock stir_rod --home --approach-speed 0.04 --joint-speed 0.5
PYTHONNOUSERSITE=1 python3 tool_change.py undock stir_rod --home --approach-speed 0.04 --joint-speed 0.5
```

**반복 시험 (막대 툴, 2026-12-04 12:51–12:58).** 위 두 명령을 번갈아 5사이클 돌렸다. 10개 명령이 모두 성공했고,
각각 33.9–35.9 s였다. 펄스는 모두 code 0이다. 결합은 센서가 없어서 작성자가 눈으로 본다.

**막대 툴 ↔ AG-95 번갈아 (2026-12-04 오후).**
- AG-95 결합 자세를 +x로 2 mm 더 옮겼다(작성자: dock이 포크 끝까지 들어가지 않았다). 그 뒤 undock과 dock 모두 성공했다.
- 슬롯마다 속도를 `tool_rack.yaml`에 둔다(`line_speed`, `joint_speed`). dock, undock, change가 이 값을 기본으로 쓰고, 명령줄 옵션이 있으면 그쪽이 우선한다.
- AG-95를 2배(40 mm/s, 0.5 rad/s)로 올렸다. undock 33.5 s, dock 33.6 s로 둘 다 성공했다(1배일 때 약 50 s).
- AG-95 release를 2 mm 높였다(작성자). docked를 2 mm 올리고 `press: 0.002`를 두어, undock은 예전 높이에서 lock한다.
  entry와 exit의 첫 구간을 2 mm씩 줄여서 미끄러져 들어가고 나오는 높이는 그대로다.
  2배 속도로 undock 33.2 s, dock 33.5 s, 둘 다 성공했다. **그 뒤 작성자가 취소해서 되돌렸다**(press 없음, 4 / 4.3 mm).

**바로 바꾸기 `change` (2026-12-04 13:14–13:26).** 작성자 요청: 한 툴을 놓은 뒤 home을 거치지 않고 다른 툴로 바로 간다.
`change A B --home`은 A를 dock하고, 빈 master가 A 거치대를 빠져나온 자리에서 MoveIt으로 B의 approach 끝까지 간 뒤 B를 undock하고 home으로 간다.

```bash
PYTHONNOUSERSITE=1 python3 tool_change.py change stir_rod ag95 --home
PYTHONNOUSERSITE=1 python3 tool_change.py change ag95 stir_rod --home
```

- 두 방향을 번갈아 5사이클 + 첫 1회, 모두 11번 돌렸다. 모두 성공했고 펄스는 모두 code 0이었다.
- 한 번에 55.7–57.7 s 걸렸다. 거치대 사이 이동은 5 s였다(dock과 undock을 home 거쳐 따로 하면 약 68 s).
- MoveIt은 거치대를 모른다. 거치대 사이 경로는 작성자가 지켜보며 확인했다.
