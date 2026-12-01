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
  config_file:=$HOME/sdl_ws/src/sdl_project/scripts/real_cell/fr5_stage1.config.yaml
```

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
   PYTHONNOUSERSITE=1 python3 tool_change.py teach ag95            # 기본 approach 0,0,0.08
   PYTHONNOUSERSITE=1 python3 tool_change.py teach stir_rod --approach 0,0,0.08
   PYTHONNOUSERSITE=1 python3 tool_change.py show
   ```
   `show`는 각 슬롯의 직선 경로를 IK로 풀어 보인다. 특이점·관절 한계·관절 점프가 있으면
   `REFUSED`와 이유가 나오니 자세나 approach를 바꿔 다시 가르친다.

## 5. 툴 교체

먼저 `--dry-run`으로 경로만 확인하고, 그다음 실제로:
```bash
PYTHONNOUSERSITE=1 python3 tool_change.py dock ag95 --dry-run
PYTHONNOUSERSITE=1 python3 tool_change.py dock ag95            # AG-95를 거치대에 두고 놓는다
PYTHONNOUSERSITE=1 python3 tool_change.py undock stir_rod      # 막대 툴을 집어 온다
PYTHONNOUSERSITE=1 python3 tool_change.py change stir_rod ag95 # 막대를 두고 AG-95를 다시 집는다
```
- 위쪽 접근점까지는 MoveIt(`--via direct`면 관절 공간 직선). 내려가고 올라오는 8 cm는 trajectory
  controller로 직선, 코사인 속도(최고 `--approach-speed`, 기본 20 mm/s → 6.3 s).
- 결합 여부를 알려주는 센서는 없다: **들어 올린 뒤 툴이 붙어 있는지 눈으로 확인**하고 영상에 남긴다.
- AG-95가 플랜지에서 빠지면 로봇 컨트롤러가 아는 부하(펜던트의 툴 부하 설정)와 실제 부하가
  AG-95 무게만큼 달라진다. 빈 플랜지로 올라올 때 충돌 감지가 걸리면 펜던트 부하 설정을 확인한다.

## 6. 반복 신뢰도

`change stir_rod ag95` / `change ag95 stir_rod`를 번갈아 N회(예: 10회) 돌리고, 매회 결합을
눈으로 확인해 기록한다. `log.csv`에는 단계별 성공/실패와 펄스 결과가 남는다. 실패가 나면 그 자리에서
멈추고 원인(위치 오차, 펄스, 결합)을 적는다.
